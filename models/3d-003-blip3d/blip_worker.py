"""Private pinned BLIP-3D, no web endpoint and no Hub calls on the GPU."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

from runtime.serving.mesh_gpu import PRO,ADA,TRELLIS_WHEELS,gpu_profile,audit_native_wheels,assert_torch_device,no_parameter_offload,attention_smoke,measure_host_memory,host_stage
from blip_contract import SOURCE, TRELLIS, check_glb, contract, selection, spec_for

CODE = Path("/opt/blip-src")
ABI = "cp311-torch2.10.0-cu130-sm120"
# Keying by complete profile makes identical calls reusable. Only the current one stays alive.
_ENGINE = None


def environment():
    import importlib.metadata as md
    import torch
    if sys.version_info[:2] != (3, 11) or torch.__version__.split("+")[0] != "2.10.0" or torch.version.cuda != "13.0":
        raise RuntimeError("BLIP native ABI mismatch")
    for path, rev in ((CODE, SOURCE), (CODE/"third_party/TRELLIS.2", TRELLIS)):
        if subprocess.check_output(["git","-C",str(path),"rev-parse","HEAD"],text=True).strip()!=rev:
            raise RuntimeError("Wrong pinned source: "+str(path))
    subprocess.run(["git","-C",str(CODE/"third_party/TRELLIS.2"),"apply","--reverse","--check",
                    str(CODE/"third_party/patches/trellis2-blip3d.patch")],check=True)
    versions = {k:md.version(k) for k in ("flash-attn","cumesh","o-voxel","nvdiffrast","flex-gemm",
                                            "transformers","torch","torchvision","triton")}
    for name in ("flash-attn","cumesh","o-voxel","nvdiffrast","flex-gemm"):
        if not any(str(p).endswith(".so") for p in md.files(name) or []):
            raise RuntimeError("No precompiled native library for "+name)
    import importlib.util
    old=CODE/"third_party/TRELLIS.2/o-voxel/o_voxel/postprocess.py"
    installed=Path(importlib.util.find_spec("o_voxel").origin).with_name("postprocess.py")
    if old.read_bytes()!=installed.read_bytes(): raise RuntimeError("Exporter missing BLIP alpha patch")
    return versions


@measure_host_memory
def cpu_audit(resolution, material,gpu=PRO,material_diagnostic=False):
    from concurrent.futures import ThreadPoolExecutor
    from runtime.config.model_cache import verify_cache
    host_stage("abi_and_wheels")
    versions = environment()
    native_audit=audit_native_wheels(gpu,TRELLIS_WHEELS)
    # Import exactly those CPU-safe classes the GPU route will need. FlexGEMM, CUDA
    # capability selection and rasterization are verified only on a real GPU.
    import inspect
    from blip3d.utils import backend
    backend.setup("eval")
    from blip3d.infer.pipeline import Pipeline
    from blip3d.cond.encoder import QWEN_DEFAULT, DINO_DEFAULT
    from transformers import AutoModelForImageTextToText, DINOv3ViTModel, AutoProcessor
    if not {"ss","shape","shape_1024","tex_1024"} <= set(inspect.signature(Pipeline.cascade_1024).parameters):
        raise RuntimeError("Missing native HR tower signature")
    if not {"prep","seed","prep_1024","resolution","max_num_tokens"} <= set(inspect.signature(Pipeline.generate).parameters):
        raise RuntimeError("Unexpected native sampler signature")
    lock = selection(resolution, material)
    paths, fingerprint = verify_cache(spec_for(resolution, material), phase="blip_cpu")
    qwen=lock["qwen"]
    if QWEN_DEFAULT!=qwen["model"]+"@"+qwen["revision"] or DINO_DEFAULT!="camenduru/dinov3-vitl16-pretrain-lvd1689m@3c276edd87d6f6e569ff0c4400e086807d0f3881":
        raise RuntimeError("Upstream encoder identities changed")
    processor=AutoProcessor.from_pretrained(str(paths["qwen"]),local_files_only=True)
    if not getattr(processor,"image_processor",None) or not getattr(processor,"tokenizer",None):
        raise RuntimeError("Incomplete verified Qwen vision processor")
    host_stage("weights_audit")
    jobs = [(paths[k]/name, file) for k,repo in lock.items() for name,file in repo["files"].items()]
    def audit(job):
        p,f=job; size=p.stat().st_size
        if size!=f["size"]: raise ValueError("Bad size: "+str(p))
        if "sha256" in f: h=hashlib.sha256(); expected=f["sha256"]
        else: h=hashlib.sha1(b"blob "+str(size).encode()+b"\0"); expected=f["git_blob_id"]
        with p.open("rb") as stream:
            for block in iter(lambda:stream.read(4*1024**2),b""): h.update(block)
        if expected!=h.hexdigest(): raise ValueError("Bad digest: "+str(p))
        return size
    with ThreadPoolExecutor(max_workers=3) as ex: total=sum(ex.map(audit,jobs))
    report=dict(status="passed",abi="cp311-torch2.10.0-cu130-"+gpu_profile(gpu)["sm"],gpu_profile=gpu_profile(gpu),native_architecture_gate=native_audit,versions=versions,source=SOURCE,files=len(jobs),bytes=total,
                cache_fingerprint=fingerprint,sha_checked=True)
    if material_diagnostic:
        if material!="pbr":raise ValueError("Material diagnostic requires PBR")
        from runtime.serving.ovoxel_material_diagnostic import diagnostic_gate
        report["material_diagnostic_gate"]=diagnostic_gate()
    return report


def make_engine(paths, resolution, material, temp):
    from blip3d.utils import backend
    import yaml
    # Upstream expects HF snapshots; references point to verified shared files, never copy weights.
    root=Path(temp); hub=root/"hub"
    lock=selection(resolution, material)
    for k in ("dino","qwen"):
        s=lock[k]; alias=("camenduru/dinov3-vitl16-pretrain-lvd1689m","3c276edd87d6f6e569ff0c4400e086807d0f3881") if k=="dino" else (s["model"],s["revision"])
        link=hub/("models--"+alias[0].replace("/","--"))/"snapshots"/alias[1]
        link.parent.mkdir(parents=True,exist_ok=True); link.symlink_to(paths[k],target_is_directory=True)
    cfg=root/"paths.yaml"
    cfg.write_text(yaml.safe_dump(dict(runs=str(paths["model"]), hf_cache=str(root), data_root=str(root),
        manifests=str(root),trellis2_ckpt=str(paths["dec"]),ss_decoder=str(paths["ss"]/"ckpts/ss_dec_conv3d_16l8_fp16"))))
    os.environ["BLIP3D_PATHS"]=str(cfg)
    backend.setup("eval")
    from blip3d.utils.paths import get_paths
    get_paths.cache_clear()
    from blip3d.infer.pipeline import Pipeline
    from blip3d.models.flows import load_tower
    p=lambda k:str(paths["model"]/(k+"_ema"))
    if resolution==1024:
        return Pipeline.cascade_1024(p("ss"),p("shape"),p("shape_1024"), p("tex_1024") if material=="pbr" else None)
    if material=="pbr": return Pipeline.separate(p("ss"),p("shape"),p("tex"))
    return Pipeline("separate",towers={k:load_tower(k,p(k),layout="released",device="cuda") for k in ("ss","shape")})


def generate(pipe, text, views, resolution, material, seed):
    prep_hr=None
    if text is not None: prep=pipe.prep_text(text)
    elif len(views)==1:
        prep=pipe.prep_render(views[0])
        if resolution==1024: prep_hr=pipe.prep_render(views[0],dino_size=1024)
    else: prep=pipe.prep_renders(views)
    if resolution==512 and material=="geometry":
        # Upstream run_cascade requires a texture tower. Reuse its exact geometry operations; no phantom texture work.
        from blip3d.infer.cascade import _cu, sample_ss_released, occ_to_coords, sample_shape, Latents
        from blip3d.infer.presets import preset_for
        record=pipe.encoder.encode([prep])[0]; preset=preset_for(prep["modality"])
        ss=pipe.towers["ss"]; shape=pipe.towers["shape"]
        c,u=_cu(ss,record,preset)
        coords,info=occ_to_coords(pipe.dec.ss,sample_ss_released(ss.flow,c,u,preset.ss,seed),max_voxels=preset.max_voxels)
        if info["empty"]: raise ValueError("Empty sparse structure")
        c,u=_cu(shape,record,preset); raw=sample_shape(shape.flow,c,u,coords,preset.shape,seed).feats.float()
        raw=raw*pipe.stats.shape_std+pipe.stats.shape_mean
        return Latents(coords,raw,raw.new_empty((0,32)),dict(info,preset=preset.as_dict()))
    return pipe.generate(prep,seed=seed,prep_1024=prep_hr,resolution=resolution,max_num_tokens=49152)


@measure_host_memory
def run_gpu(text, data, resolution, material, seed, expected, fingerprint, run_id, repeat=1,gpu=PRO,diagnostic=None):
    if type(repeat) is not int or repeat not in (1,2): raise ValueError("repeat must be 1 or 2")
    import threading
    import pynvml as nv
    nv.nvmlInit()
    stop=threading.Event();peak=[None];errors=[]
    def sample():
        try:
            handle=nv.nvmlDeviceGetHandleByIndex(0)
            while True:
                used=nv.nvmlDeviceGetMemoryInfo(handle).used
                peak[0]=max(peak[0] or 0,used)
                if stop.wait(.2): break
        except Exception as exc: errors.append(type(exc).__name__)
    thread=threading.Thread(target=sample,daemon=True);thread.start()
    try:
        report=_run(text,data,resolution,material,seed,expected,fingerprint,run_id,gpu,diagnostic)
        if repeat==2:
            report["warm"]=_run(text,data,resolution,material,seed,expected,fingerprint,run_id+"-warm",gpu,diagnostic)
    finally:
        stop.set();thread.join(timeout=3);nv.nvmlShutdown()
    report.update(peak_nvml_sampled_gib=peak[0]/2**30 if peak[0] else None,
                  nvml_interval_ms=200,nvml_errors=errors)
    return report


def _run(text, data, resolution, material, seed, expected, fingerprint, run_id,gpu=PRO,diagnostic=None):
    global _ENGINE
    from runtime.config.model_cache import verify_cache
    from runtime.serving.modal_setup import model_volume
    from runtime.utils.outputs import validate_path_component
    from runtime.utils.files import atomic_json
    import torch
    validate_path_component(run_id)
    request=contract(text,data,resolution,material,seed)
    if request!=expected: raise ValueError("Request identity mismatch")
    paths,fp=verify_cache(spec_for(resolution,material), phase="blip_gpu")
    if fp!=fingerprint: raise ValueError("CPU weight audit stale")
    assert_torch_device(torch,gpu)
    versions=environment(); name=torch.cuda.get_device_name(0)
    if diagnostic:
        from runtime.serving.ovoxel_material_diagnostic import Capture,diagnostic_gate,LAYOUT
        if diagnostic!=diagnostic_gate() or material!="pbr":raise RuntimeError("Material diagnostic gate mismatch")
    # Reject implicit CUDA C++ extension compilation. Allow shape-dependent Triton kernels with ABI-specific cache.
    from torch.utils import cpp_extension
    def refuse(*a,**k): raise RuntimeError("Runtime C++/CUDA extension build forbidden; provide matching wheels")
    cpp_extension.load=cpp_extension.load_inline=refuse
    smoke=attention_smoke(torch,gpu,flash=True)
    from blip3d.infer.export import decode, export_glb
    # backend.setup must precede any import of trellis2.
    k=(fp,resolution,material,gpu)
    if _ENGINE is not None and _ENGINE[0]!=k: raise RuntimeError("Dedicated container already owns a different profile")
    torch.cuda.reset_peak_memory_stats(); timings={}
    sync=lambda:(torch.cuda.synchronize(),time.perf_counter())[1]
    host_stage("weights_load")
    start=sync()
    if _ENGINE is None:
        cache=tempfile.TemporaryDirectory(); pipe=make_engine(paths,resolution,material,cache.name)
        _ENGINE=(k,pipe,cache)
    pipe=_ENGINE[1]
    def verify_resident():
        if gpu==ADA:
            no_parameter_offload(m for m in [m for tower in pipe.towers.values() for m in (tower.flow,tower.connector)]+[pipe.encoder.qwen,pipe.encoder.dino.model,pipe.dec.ss,pipe.dec.shape,pipe.dec.tex] if m is not None)
    verify_resident()
    cursor=sync();timings["load_s"]=cursor-start
    with tempfile.TemporaryDirectory() as td, torch.inference_mode():
        views=[]
        for i,img in enumerate(data):
            path=Path(td)/f"view-{i}";path.write_bytes(img);views.append(str(path))
        host_stage("conditioning_sampling")
        lat=generate(pipe,text,views,resolution,material,seed)
        if lat.info.get("empty") or int(lat.resolution)!=resolution: raise ValueError("Empty geometry or resolution fallback")
        t=sync();timings["conditioning_sampling_s"]=t-cursor;cursor=t
        host_stage("decode")
        if diagnostic:
            from runtime.serving.ovoxel_material_diagnostic import array_archive
            latent_info=array_archive(Path(td)/"pbr-latents.npz",{"coords":lat.coords,"shape_raw":lat.shape_raw,"tex_raw":lat.tex_raw})
        mesh=decode(pipe.dec.shape,pipe.dec.tex if material=="pbr" else None,lat)
        verify_resident()
        t=sync();timings["decode_s"]=t-cursor;cursor=t
        if lat.info.get("fill_holes_failed"): raise RuntimeError("Mesh fill_holes failed: "+str(lat.info["fill_holes_failed"]))
        host_stage("mesh_material_export")
        glb=Path(td)/"asset.glb"
        if material=="pbr":
            if not hasattr(mesh,"attrs"): raise ValueError("Missing PBR attributes")
            if diagnostic:
                import o_voxel.postprocess as op
                if mesh.layout!=LAYOUT:raise RuntimeError("Unexpected diagnostic channel layout")
                capture=Capture(Path(td),"pbr")
                with capture.instrument(op):export_glb(mesh,str(glb))
            else:export_glb(mesh,str(glb))
        else:
            import trimesh
            verts=mesh.vertices.detach().cpu().numpy()[:,[0,2,1]].copy();verts[:,2]*=-1
            trimesh.Trimesh(verts,mesh.faces.detach().cpu().numpy(),process=False).export(glb)
        t=sync();timings["mesh_glb_export_s"]=t-cursor;cursor=t
        host_stage("artifact_verify")
        info=check_glb(glb,material);t=sync();timings["qa_s"]=t-cursor;cursor=t
        out=Path("/data/model-results/blip3d")/run_id
        out.mkdir(parents=True,exist_ok=False)
        import shutil
        shutil.copyfile(glb,out/"asset.glb")
        report=dict(status="passed",run_id=run_id,source=SOURCE,model_revision=selection(resolution,material)["model"]["revision"],
                    gpu=name,sm=gpu_profile(gpu)["sm"][2:],abi="cp311-torch2.10.0-cu130-"+gpu_profile(gpu)["sm"],gpu_profile=gpu_profile(gpu),native_attention_smoke=smoke,versions=versions,request=request,timings=timings,asset=info,
                    settings=lat.info,precision="released mixed BF16 / FP32; upstream FP16 decoder weights",
                    peak_torch_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                    peak_torch_reserved_gib=torch.cuda.max_memory_reserved()/2**30,cache_fingerprint=fp)
        if diagnostic:
            report["material_diagnostic"]=capture.finish(glb)
            if report["material_diagnostic"]["exporter_sha256"]!=diagnostic["exporter_sha256"]:raise RuntimeError("Exporter source changed")
            report["material_diagnostic"]["decoded_latent_inputs"]=latent_info
            report["material_diagnostic"]["artifacts"]["pbr-latents.npz"]={"sha256":latent_info["sha256"],"bytes":latent_info["bytes"]}
            for filename in report["material_diagnostic"]["artifacts"]:
                shutil.copyfile(Path(td)/filename,out/filename)
        host_stage("artifact_commit")
        atomic_json(out/"receipt.json",report); model_volume().commit()
        timings["write_commit_s"]=sync()-cursor;return report
