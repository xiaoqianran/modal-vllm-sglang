"""Native Fast-TRELLIS2 profile comparison, using immutable original weights."""
import hashlib
import io
import json
import subprocess
import sys
from pathlib import Path
from runtime.serving.mesh_gpu import PRO,ADA,TRELLIS_WHEELS,gpu_profile,audit_native_wheels,assert_torch_device,require_profile,forbid_runtime_extensions,attention_smoke,measure_host_memory,host_stage

SOURCE = "8641f9e3a30e5e95035ddc4ed7cd6da9adda720d"
ROOT = Path("/opt/fast-trellis2")
SETTINGS = {"pipeline":"1536_cascade","resolution":1536,"steps":12,"seed":42,
            "max_num_tokens":98304,"faces":2000000,"texture_size":4096,
            "low_vram":False,"remesh":True,"profiles":["native","sage"]}
STAGES = ("sparse_structure", "shape_slat", "tex_slat")

def image_info(data):
    from PIL import Image
    with Image.open(io.BytesIO(data)) as im:
        im.load()
        if im.mode != "RGBA" or im.getextrema()[3][0] == 255:
            raise ValueError("RGBA foreground image required")
        # Upstream preprocess_image computes its square from alpha > 0.8*255
        # after downscaling. Reject empty/zero-width crops before paying for GPU.
        alpha=im.getchannel("A")
        scale=min(1,1024/max(im.size))
        if scale<1:
            size=(int(im.width*scale),int(im.height*scale))
            if min(size)<1:raise ValueError("RGBA foreground aspect ratio exceeds preprocessing bound")
            # Resize the full RGBA image to mirror the upstream PIL behavior.
            alpha=im.resize(size,Image.Resampling.LANCZOS).getchannel("A")
        bounds=alpha.point(lambda v:255 if v>204 else 0).getbbox()
        if bounds is None or max(bounds[2]-bounds[0],bounds[3]-bounds[1])<3:
            raise ValueError("RGBA foreground requires a nonempty solid (>0.8 alpha) crop")
        return {"sha256":hashlib.sha256(data).hexdigest(),"size":list(im.size),"mode":im.mode}

def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def environment_gate():
    import inspect
    import importlib
    from importlib.metadata import version
    import torch
    if torch.__version__.split("+")[0] != "2.10.0" or torch.version.cuda != "13.0":
        raise RuntimeError("Wrong Torch/CUDA ABI")
    if subprocess.check_output(["git","-C",str(ROOT),"rev-parse","HEAD"],text=True).strip()!=SOURCE:
        raise RuntimeError("Fast-TRELLIS2 source mismatch")
    sys.path.insert(0,str(ROOT))
    from types import SimpleNamespace as NS
    from transformers import DINOv3ViTModel
    import ast
    import runpy
    if torch.cuda.is_available():
        from trellis2.pipelines import Trellis2ImageTo3DPipeline
        from trellis2.modules.attention.sage import set_sage_attention
        from o_voxel.postprocess import to_glb
        from flex_gemm.ops.spconv import sparse_submanifold_conv3d
        from flex_gemm.ops.grid_sample import grid_sample_3d
        from cumesh import CuMesh
        import nvdiffrast.torch
        import sageattention
        import flash_attn
        run_args=set(inspect.signature(Trellis2ImageTo3DPipeline.run).parameters)
        export_args=set(inspect.signature(to_glb).parameters)
    else:
        # FlexGEMM selects GPU tuning tables on import; do not spoof CUDA
        # on a CPU. Verify installed wheel files and source contracts instead.
        from importlib.metadata import distribution
        def function_args(path,name):
            tree=ast.parse(Path(path).read_text())
            node=next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name==name)
            return {a.arg for a in node.args.args+node.args.kwonlyargs}
        for name in ("sageattention","flash_attn","cumesh","o_voxel","flex_gemm","nvdiffrast"):
            if importlib.util.find_spec(name) is None: raise RuntimeError("Missing installed module "+name)
        set_sage_attention=runpy.run_path(str(ROOT/"trellis2/modules/attention/sage.py"))["set_sage_attention"]
        run_args=function_args(ROOT/"trellis2/pipelines/trellis2_image_to_3d.py","run")
        export_args=function_args(distribution("o-voxel").locate_file("o_voxel/postprocess.py"),"to_glb")
    m=NS(blocks=[NS(self_attn=NS(attn_mode="full",attn_backend=None),
                     cross_attn=NS(attn_backend=None))])
    assert set_sage_attention(m,"auto")==1
    assert m.blocks[0].self_attn.attn_backend=="sage" and m.blocks[0].cross_attn.attn_backend is None
    assert set_sage_attention(m,None)==1 and m.blocks[0].self_attn.attn_backend is None
    assert {"return_latent","max_num_tokens"}.issubset(run_args)
    assert {"texture_size","decimation_target","remesh"}.issubset(export_args)
    return {"source":SOURCE,"versions":{name:version(name) for name in
             ("torch","torchvision","transformers","triton","sageattention","flash-attn",
              "cumesh","o-voxel","flex-gemm","nvdiffrast")},
            "cuda_available":torch.cuda.is_available(),"sage_cpu_switch":True,"gpu_imports_verified":torch.cuda.is_available()}

def cached(spec, lock, audit=False):
    from runtime.config.model_cache import verify_cache
    paths,fp=verify_cache(spec,phase="trellis2_sage")
    for e in lock:
        p=paths[e["root"]]/e["name"]
        if p.stat().st_size!=e["size"] or (audit and digest(p)!=e["sha256"]):
            raise RuntimeError("Weight integrity mismatch: "+e["name"])
    return paths,fp

def config(paths):
    from runtime.utils.files import read_json
    model=read_json(paths["model"]/"pipeline.json")
    args=model["args"]
    if args["image_cond_model"]["args"]["model_name"]!="facebook/dinov3-vitl16-pretrain-lvd1689m":
        raise RuntimeError("Unexpected image encoder")
    args["image_cond_model"]["args"]["model_name"]=str(paths["dino"])
    args["rembg_model"]["args"]["model_name"]="/opt/disabled-rgba-rembg"
    for k,v in args["models"].items():
        if v.startswith("microsoft/TRELLIS-image-large/"):
            v=paths["decoder"]/v.removeprefix("microsoft/TRELLIS-image-large/")
        else:
            v=paths["model"]/v
        if not Path(str(v)+".json").is_file() or not Path(str(v)+".safetensors").is_file():
            raise RuntimeError("Missing local checkpoint "+str(v))
        args["models"][k]=str(v)
    for stage in STAGES:
        if args[stage+"_sampler"]["name"]!="FlowEulerGuidanceIntervalSampler" or args[stage+"_sampler"]["params"]["steps"]!=12:
            raise RuntimeError("Unexpected upstream sampler")
    args["low_vram"]=False
    return model

@measure_host_memory
def env_only(gpu=PRO,engine=None):
    host_stage("abi_and_wheels")
    result=environment_gate()
    if result["cuda_available"]: raise RuntimeError("CPU gate allocated GPU")
    packages=TRELLIS_WHEELS+(("sageattention",) if engine in (None,"sage","ab") else ())
    audit=audit_native_wheels(gpu,packages,require_exact=("sageattention",) if "sageattention" in packages else ())
    return {"status":"passed","environment_gate":result,"gpu_tested":False,"gpu_profile":gpu_profile(gpu),"native_architecture_gate":audit}

def profiles_for(engine, export_ab=False):
    if engine not in (None, "native", "sage", "ab"):
        raise ValueError(f"Unknown attention profile: {engine}")
    if export_ab:
        if engine not in (None, "sage"):
            raise ValueError("Export experiments require the Sage generator")
        return ["sage"]
    return list(SETTINGS["profiles"]) if engine in (None, "ab") else [engine]


def check_profile_gate(gate, profiles):
    # Historic gate had no engine field and authorized the original paired run.
    legacy = profiles_for(None, bool(gate.get("export_gate")))
    if gate.get("generator_profiles", legacy) != profiles:
        raise RuntimeError("Matching CPU generator profile gate required")


@measure_host_memory
def preflight(data, spec, lock, export_ab=False, xatlas_only=False, engine=None,gpu=PRO,defer_cpu=False,material_diagnostic=False):
    host_stage("abi_and_wheels")
    gate=env_only(gpu,engine)
    host_stage("weights_audit")
    paths,fp=cached(spec,lock,audit=True)
    config(paths)
    if material_diagnostic:
        if export_ab:raise ValueError("Material diagnostic requires native export")
        from runtime.serving.ovoxel_material_diagnostic import diagnostic_gate
        gate["material_diagnostic"]=diagnostic_gate()
    if export_ab:
        from uv_atlas import cpu_gate
        from export_pair import verify_export_source,cpu_finish_versions
        if defer_cpu and not xatlas_only: raise RuntimeError("Deferred CPU requires xatlas")
        gate["export_gate"]={"ovoxel_source":verify_export_source(),"xatlas_only":xatlas_only,"atlas":None if xatlas_only else cpu_gate(),"cpu_finish":defer_cpu,
                             "cpu_finish_versions":cpu_finish_versions() if defer_cpu else None}
    return {**gate,"generator_profiles":profiles_for(engine,export_ab),"fingerprint":fp,"input":image_info(data),"settings":SETTINGS,
            "weight_hashes":{e["root"]+"/"+e["name"]:e["sha256"] for e in lock}}

@measure_host_memory
def run_gpu(run_id,data,spec,lock,gate,engine=None,gpu=PRO):
    require_profile(gate,gpu,TRELLIS_WHEELS+(("sageattention",) if engine in (None,"sage","ab") else ()))
    import functools
    import gc
    import tempfile
    import time
    import torch
    if gpu==ADA: forbid_runtime_extensions()
    import modal
    import sageattention
    from PIL import Image
    from runtime.config.storage import runtime_volume_name,VOLUME_VERSION
    from runtime.utils.files import atomic_json
    from wangp_runner import inspect_glb

    export_ab = bool(gate.get("export_gate"))
    defer_cpu=gate.get("export_gate",{}).get("cpu_finish",False)
    profiles = profiles_for(engine,export_ab)
    diagnostic=gate.get("material_diagnostic")
    if diagnostic:
        from runtime.serving.ovoxel_material_diagnostic import Capture,diagnostic_gate
        if export_ab or diagnostic!=diagnostic_gate():raise RuntimeError("Material diagnostic gate mismatch")
    check_profile_gate(gate,profiles)
    if export_ab:
        from export_pair import verify_export_source, run_pair,stage_cpu_finish,cpu_finish_versions
        xatlas_only = gate["export_gate"].get("xatlas_only", False)
        if gate["export_gate"]["ovoxel_source"] != verify_export_source():
            raise RuntimeError("Export gate mismatch")
        if defer_cpu and (not xatlas_only or cpu_finish_versions()!=gate["export_gate"]["cpu_finish_versions"]):
            raise RuntimeError("Deferred CPU environment changed")
        if not xatlas_only:
            from uv_atlas import ATLAS_SOURCE, load_atlas
            if gate["export_gate"]["atlas"]["source"] != ATLAS_SOURCE:
                raise RuntimeError("Atlas source mismatch")
            load_atlas()
    evidence=environment_gate()
    if not evidence["cuda_available"] or evidence["versions"]!=gate["environment_gate"]["versions"]:
        raise RuntimeError("Environment mismatch")
    assert_torch_device(torch,gpu)
    smoke=attention_smoke(torch,gpu,flash=True,sage="sage" in profiles)
    paths,fp=cached(spec,lock)
    if fp!=gate["fingerprint"] or image_info(data)!=gate["input"] or gate["settings"]!=SETTINGS:
        raise RuntimeError("CPU gate mismatch")
    from trellis2.pipelines import Trellis2ImageTo3DPipeline
    from o_voxel.postprocess import to_glb
    out=Path("/data/model-results/trellis2-sage")/run_id
    out.mkdir(parents=True,exist_ok=False)
    volume=modal.Volume.from_name(runtime_volume_name(),version=VOLUME_VERSION)
    ref=out/"reference.png"; ref.write_bytes(data)
    receipt={"status":"running","gpu_profile":gpu_profile(gpu),"native_attention_smoke":smoke,"generator_profiles":profiles,"source":SOURCE,"settings":SETTINGS,"input":gate["input"],
             "hardware":torch.cuda.get_device_name(),"gpu_memory_bytes":torch.cuda.get_device_properties(0).total_memory,
             "versions":evidence["versions"],"runs":[]}
    start=time.perf_counter()
    def persist():
        atomic_json(out/"receipt.json",receipt); volume.commit()
    persist()
    try:
        with tempfile.TemporaryDirectory() as td:
            Path(td,"pipeline.json").write_text(json.dumps(config(paths)))
            t=time.perf_counter()
            host_stage("weights_load")
            pipe=Trellis2ImageTo3DPipeline.from_pretrained(td)
            pipe.low_vram=False
            pipe.cuda()
            torch.cuda.synchronize()
            receipt["load_seconds"]=time.perf_counter()-t
            for model in list(pipe.models.values())+[pipe.image_cond_model.model]:
                if any(p.device.type!="cuda" for p in model.parameters()):
                    raise RuntimeError("Model parameters are not CUDA resident")
            dispatch=[0]
            old_sage=sageattention.sageattn
            @functools.wraps(old_sage)
            def observed(*args,**kwargs):
                dispatch[0]+=1
                return old_sage(*args,**kwargs)
            sageattention.sageattn=observed
            try:
                names=["reference.png"]
                for profile in profiles:
                    torch.cuda.reset_peak_memory_stats()
                    pipe.configure_profile(profile,pipeline_type=SETTINGS["pipeline"])
                    if pipe.enable_faster or pipe.low_vram:
                        raise RuntimeError("Unexpected cache or offload")
                    for stage in STAGES:
                        if getattr(pipe,stage+"_sampler_params")["steps"]!=SETTINGS["steps"]:
                            raise RuntimeError("Sampler step mismatch")
                    dispatch[0]=0
                    t=time.perf_counter()
                    host_stage("generation_"+profile)
                    def generate():
                        return pipe.run(Image.open(ref),seed=SETTINGS["seed"],
                            pipeline_type=SETTINGS["pipeline"],max_num_tokens=SETTINGS["max_num_tokens"],
                            return_latent=True)
                    if diagnostic:
                        from runtime.serving.ovoxel_material_diagnostic import trellis_texture_state
                        latent_name=profile+"-texture-state.npz"
                        with trellis_texture_state(pipe,out/latent_name) as latent_state:
                            meshes,latents=generate()
                    else:meshes,latents=generate()
                    torch.cuda.synchronize()
                    generated=time.perf_counter()
                    actual=int(latents[2]); tokens=len(latents[0].coords)
                    if actual!=SETTINGS["resolution"]:
                        raise RuntimeError("Geometry resolution silently reduced: "+str(actual))
                    if bool(dispatch[0])!=(profile=="sage"):
                        raise RuntimeError("Wrong Sage kernel dispatch")
                    del latents
                    mesh=meshes[0]; raw_faces=len(mesh.faces)
                    host_stage("mesh_material_export_"+profile)
                    if export_ab:
                        receipt["experiment"]="export-cpu-finish" if defer_cpu else "export-xatlas" if xatlas_only else "export-uv"
                        receipt["runs"].append({"profile":profile,"actual_resolution":actual,
                            "tokens":tokens,"generation_seconds":generated-t,"sage_calls":dispatch[0]})
                        persist()
                        if defer_cpu:
                            names.extend(stage_cpu_finish(mesh,out,SETTINGS,receipt,persist))
                            receipt["runs"][-1]["peak_torch_allocated_bytes"]=torch.cuda.max_memory_allocated()
                            receipt["runs"][-1]["peak_torch_reserved_bytes"]=torch.cuda.max_memory_reserved()
                        else:
                            names.extend(run_pair(mesh,out,SETTINGS,receipt,persist,xatlas_only=xatlas_only))
                        break
                    mesh.simplify(16777216)
                    def bake():
                        return to_glb(vertices=mesh.vertices,faces=mesh.faces,attr_volume=mesh.attrs,
                            coords=mesh.coords,attr_layout=mesh.layout,voxel_size=mesh.voxel_size,
                            aabb=[[-.5,-.5,-.5],[.5,.5,.5]],decimation_target=SETTINGS["faces"],
                            texture_size=SETTINGS["texture_size"],remesh=SETTINGS["remesh"],verbose=True)
                    if diagnostic:
                        import o_voxel.postprocess as op
                        from runtime.serving.ovoxel_material_diagnostic import LAYOUT
                        if mesh.layout!=LAYOUT:raise RuntimeError("Unexpected diagnostic channel layout")
                        capture=Capture(out,profile)
                        with capture.instrument(op):glb=bake()
                    else:glb=bake()
                    filename=profile+".glb"
                    names.append(filename)
                    glb.export(str(out/filename),extension_webp=False)
                    torch.cuda.synchronize()
                    ended=time.perf_counter()
                    result={"profile":profile,"generation_seconds":generated-t,"export_seconds":ended-generated,
                        "total_seconds":ended-t,"actual_resolution":actual,"tokens":tokens,"raw_faces":raw_faces,
                        "sage_calls":dispatch[0],"peak_torch_allocated_bytes":torch.cuda.max_memory_allocated(),
                        "glb":inspect_glb(out/filename,require_native_camera=False)}
                    if diagnostic:
                        result["material_diagnostic"]=capture.finish(out/filename)
                        if result["material_diagnostic"]["exporter_sha256"]!=diagnostic["exporter_sha256"]:raise RuntimeError("Exporter source changed")
                        result["material_diagnostic"]["texture_state"]=latent_state
                        result["material_diagnostic"]["artifacts"][latent_name]={"sha256":latent_state["sha256"],"bytes":latent_state["bytes"]}
                        names.extend(result["material_diagnostic"]["artifacts"])
                        del capture
                    receipt["runs"].append(result)
                    print("PROFILE_RESULT",json.dumps(result),flush=True)
                    del mesh,meshes,glb
                    gc.collect(); torch.cuda.empty_cache()
                    persist()
            finally: sageattention.sageattn=old_sage
        accepted=defer_cpu or not export_ab or (receipt["export_ab"]["geometry_gate"] if xatlas_only else receipt["export_ab"]["sampled_quality_gate"])
        status="gpu_stage_passed" if defer_cpu else "passed" if accepted else "candidate_rejected"
        receipt.update(status=status,total_seconds=time.perf_counter()-start,
            artifacts={n:digest(out/n) for n in names})
        host_stage("artifact_commit")
        persist();return receipt
    except BaseException as exc:
        receipt.update(status="failed",error=str(exc),total_seconds=time.perf_counter()-start)
        persist();raise
