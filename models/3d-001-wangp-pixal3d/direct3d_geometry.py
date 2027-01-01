"""Geometry-only Direct3D-V3 1.1. No Qwen, SUPRA, VecShape, or background-removal weights."""
import argparse
import ast
import hashlib
import io
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import time

HERE=Path(__file__).resolve().parent
if len(HERE.parents) > 1:
    sys.path.insert(0,str(HERE.parents[1]))
from wangp_runner import SOURCE, ROOT, DIRECT3D_SHA, check_image, check_direct3d, observe_geometry
from runtime.config.model_cache import verify_cache
from runtime.utils.files import atomic_json, read_json
from runtime.utils.outputs import validate_path_component
from runtime.serving.mesh_gpu import PRO,ADA,GPUS,WAN_WHEELS,gpu_profile,assert_target,assert_torch_device,audit_native_wheels,require_profile,forbid_runtime_extensions,attention_smoke,host_memory,host_memory_record,host_stage,measure_host_memory

SETTINGS={"resolution":1536,"passes":[512,1024,1536],"steps_per_pass":15,"guidance":4.0,
          "seed":42,"max_tokens":180000,"max_faces":4000000,"precision":"BF16",
          "coordinate_policy":"native Direct3D in input mesh frame, no external axis or scale transform"}

def coarse_info(data, max_bytes=128*(1<<20)):
    if len(data)<24 or len(data)>max_bytes:
        raise ValueError("Expected a bounded binary GLB mesh")
    magic,version,size,n,fmt=struct.unpack_from("<4sIII4s",data)
    if magic!=b"glTF" or version!=2 or size!=len(data) or fmt!=b"JSON" or not 0<n<=size-20:
        raise ValueError("Invalid GLB")
    doc=json.loads(data[20:20+n])
    if doc.get("animations") or doc.get("skins") or any(b.get("uri") for b in doc.get("buffers",[])):
        raise ValueError("Only self-contained static meshes")
    triangles=[]
    for m in doc.get("meshes",[]):
        for p in m["primitives"]:
            if p.get("mode",4)!=4 or "indices" not in p:
                raise ValueError("Expected indexed triangle mesh")
            a=doc["accessors"][p["indices"]]
            pos=doc["accessors"][p["attributes"]["POSITION"]]
            if not a["count"] or a["count"]%3 or not pos["count"]:
                raise ValueError("Invalid triangle/vertex count")
            triangles.append(a["count"]//3)
    if not triangles: raise ValueError("GLB has no faces")
    return {"sha256":hashlib.sha256(data).hexdigest(),"bytes":len(data),"mesh_definition_triangles":sum(triangles)}

def check_spec(spec, lock):
    from runtime.config.model_cache import component_specs
    parts=component_specs(spec)
    expected={"direct3d_v3_bf16.safetensors","direct3d_v3/LICENSE","direct3d_v3/NOTICE",
              "dinov3_vith16plus/dinov3_vith16plus_lvd1689m_bf16.safetensors","dinov3_vith16plus/LICENSE_DINOv3.md"}
    if set(parts)!={"model"} or set(parts["model"]["required_files"])!=expected or set(lock)!=expected:
        raise RuntimeError("Geometry-only cache must not include unrelated model weights")
    if lock["direct3d_v3_bf16.safetensors"]["sha256"]!=DIRECT3D_SHA:
        raise RuntimeError("Unrecognized Direct3D checkpoint")

def mesh_stats(mesh):
    import torch
    v,f=mesh.vertices,mesh.faces
    if v.ndim!=2 or v.shape[1]!=3 or f.ndim!=2 or f.shape[1]!=3 or not len(v) or not len(f):
        raise RuntimeError("Empty or invalid triangle mesh")
    if not torch.isfinite(v).all().item() or f.min().item()<0 or f.max().item()>=len(v):
        raise RuntimeError("Nonfinite coordinates or invalid face indices")
    return {"vertices":len(v),"faces":len(f),"bounds":[v.amin(dim=0).tolist(),v.amax(dim=0).tolist()]}

def environment():
    import importlib.metadata as md
    import torch
    if torch.__version__.split("+")[0]!="2.10.0" or torch.version.cuda!="13.0":
        raise RuntimeError("Unexpected WanGP CUDA ABI")
    if subprocess.check_output(["git","-C",str(ROOT),"rev-parse","HEAD"],text=True).strip()!=SOURCE:
        raise RuntimeError("WanGP source mismatch")
    # CPU verifies native API/recipe statically without importing GPU-only WGP.
    tree=ast.parse((ROOT/"postprocessing/direct3d_refiner/wgp_bridge.py").read_text(encoding="utf8"))
    constants=next(n for n in tree.body if isinstance(n,ast.Assign) and
                   any(isinstance(t,ast.Tuple) and [x.id for x in t.elts]==["STEPS","GUIDANCE","MAX_TOKENS"] for t in n.targets))
    if ast.literal_eval(constants.value)!=(15,4.0,180000):
        raise RuntimeError("Changed Direct3D native sampling contract")
    return {"source":SOURCE,"torch":str(torch.__version__),"cuda":str(torch.version.cuda),
            "versions":{n:md.version(n) for n in ("torch","torchvision","wgpkernels","flash-attn","sagegp","triton","safetensors")},
            "cuda_available":torch.cuda.is_available()}

@measure_host_memory
def preflight(data, coarse, spec, lock, gpu=PRO):
    from weights_audit import verify_one
    host_stage("abi_and_wheels")
    env=environment()
    if env["cuda_available"]:raise RuntimeError("CPU gate received GPU")
    check_spec(spec,lock)
    native_audit=audit_native_wheels(gpu,WAN_WHEELS)
    paths,fingerprint=verify_cache(spec,phase="direct3d_geometry_only")
    host_stage("weight_audit")
    weights={}
    for name,entry in lock.items():
        if name=="direct3d_v3_bf16.safetensors":
            info=check_direct3d(paths["model"]/name)
            if (paths["model"]/name).stat().st_size != entry["size"]:
                raise RuntimeError("Direct3D size mismatch")
            weights[name]={"bytes":entry["size"],"sha256":info["sha256"]}
        else:
            weights[name]=verify_one(paths["model"]/name,entry)
    host_stage("input_mesh")
    sys.path.insert(0,str(ROOT))
    from shared.mesh3d.glb import load_mesh
    with tempfile.TemporaryDirectory() as td:
        path=Path(td)/"input.glb";path.write_bytes(coarse)
        source_stats=mesh_stats(load_mesh(path,device="cpu"))
    # The PC2 control plane deliberately has no Torch. Cross-RPC values must be plain JSON.
    receipt={"status":"passed","gpu_tested":False,"gpu_profile":gpu_profile(gpu),"native_architecture_gate":native_audit,"source":SOURCE,"settings":SETTINGS,"environment_gate":env,
            "weights":weights,"fingerprint":fingerprint,"image":check_image(data),
            "coarse":coarse_info(coarse),"input_mesh":source_stats}
    return json.loads(json.dumps(receipt,allow_nan=False))

def validate_gate(gate, data, coarse, workspace, environment_name, lock, gpu=PRO):
    require_profile(gate,gpu,WAN_WHEELS)
    expected={"status":"passed","gpu_tested":False,"source":SOURCE,"settings":SETTINGS,"image":check_image(data),
              "coarse":coarse_info(coarse),"workspace":workspace,"environment":environment_name}
    for key,value in expected.items():
        if gate.get(key)!=value:raise RuntimeError("CPU gate mismatch: "+key)
    if not gate.get("image_id") or not gate.get("fingerprint"):
        raise RuntimeError("Missing prebuilt Modal image identity/cache receipt")
    weights=gate.get("weights",{})
    if set(weights)!=set(lock) or any(weights[n]["bytes"]!=e["size"] or
        (e["sha256"] and weights[n]["sha256"]!=e["sha256"]) for n,e in lock.items()):
        raise RuntimeError("Missing immutable checkpoint audit")

@measure_host_memory
def run_gpu(run_id, data, coarse, spec, lock, gate, gpu=PRO):
    require_profile(gate,gpu,WAN_WHEELS)
    import modal
    import torch
    from PIL import Image
    from resident_3d import _whole_profile, EXPECTED, inventory, driver_memory, admit
    from wangp_runner import source_configuration
    from runtime.config.storage import runtime_volume_name,VOLUME_VERSION
    check_spec(spec,lock)
    # Read physical identity before WGP configures its allocator.
    gpu_info=subprocess.check_output(["nvidia-smi","--query-gpu=name,compute_cap","--format=csv,noheader"],text=True).strip()
    if len(gpu_info.splitlines())!=1:
        raise RuntimeError("Wrong physical GPU count")
    name,cap=gpu_info.rsplit(",",1)
    assert_target(gpu,name.strip(),tuple(map(int,cap.strip().split("."))))
    paths,fp=verify_cache(spec,phase="direct3d_geometry_only")
    if fp!=gate["fingerprint"] or gate["image"]!=check_image(data) or gate["coarse"]!=coarse_info(coarse):
        raise RuntimeError("Stale GPU input/cache")
    admit(driver_memory()["free_bytes"],sum(e["size"] for e in lock.values()))
    t=time.perf_counter()
    out=Path("/data/model-results/direct3d-geometry")/run_id
    out.mkdir(parents=True,exist_ok=False)
    volume=modal.Volume.from_name(runtime_volume_name(),version=VOLUME_VERSION)
    receipt={"status":"running","gpu_profile":gpu_profile(gpu),"source":SOURCE,"settings":SETTINGS,"fingerprint":fp,
             "image":gate["image"],"coarse":gate["coarse"],"hardware":gpu_info,"input_mesh":gate["input_mesh"]}
    def persist():
        atomic_json(out/"receipt.json",receipt);volume.commit()
    persist()
    bridge=None
    try:
        # Import environment checks only after VMM setup, to avoid pre-initializing CUDA.
        sys.path.insert(0,str(ROOT))
        if gpu==ADA: forbid_runtime_extensions()
        from shared.api import init
        conf=source_configuration(paths.values())
        conf["vram_allocator"]="vmm"
        cfg=Path("/tmp/direct-geometry/wgp_config.json")
        cfg.parent.mkdir(parents=True,exist_ok=True)
        cfg.write_text(json.dumps(conf))
        session=init(root=ROOT,config_path=cfg,output_dir=out/"native",
                     cli_args=["--offline","--attention","sdpa","--profile","1","--vram-allocator","vmm"],console_isatty=False)
        import wgp
        from mmgp import allocator
        from shared.cuda_memory import VRAM_ALLOCATOR
        from shared.mesh3d.glb import load_mesh,mesh_to_glb
        from shared.attention import attention_shared_state
        from postprocessing.direct3d_refiner.wgp_bridge import Direct3DRefinerBridge, STEPS, GUIDANCE, MAX_TOKENS
        from models.direct3d_v3 import direct3d_v3_main as native
        if VRAM_ALLOCATOR!="vmm" or allocator.active!="vmm":
            raise RuntimeError("Strict native GPU allocator required")
        assert_torch_device(torch,gpu,check_free=False)
        receipt["native_attention_smoke"]=attention_smoke(torch,gpu,flash=True)
        env=environment()
        if env["versions"]!=gate["environment_gate"]["versions"] or (STEPS,GUIDANCE,MAX_TOKENS)!=(15,4.0,180000):
            raise RuntimeError("Native GPU ABI/settings mismatch")
        selection=str(wgp.get_model_filename("direct3d_v3",quantization="bf16",dtype_policy="bf16",submodel_no=1))
        if "direct3d_v3_bf16.safetensors" not in selection or "int8" in selection.lower():
            raise RuntimeError("Non-BF16 checkpoint selection")
        receipt["session_seconds"]=time.perf_counter()-t
        host_stage("weights_load")
        bridge=Direct3DRefinerBridge()
        begun=time.perf_counter()
        with _whole_profile(wgp,"direct3d_v3"):
            bridge.runtime.model()
        manager=bridge.runtime.offloadobj
        selected=EXPECTED["direct3d_v3"]
        for n in sorted(selected):manager.ensure_model_loaded(n)
        torch.cuda.synchronize()
        modules={n:manager.models[n] for n in sorted(selected)}
        def check_resident():
            stat=allocator.stats()
            if stat["spilled"] or stat["driver_spilled"] or not selected.issubset(manager.active_models_ids):
                raise RuntimeError("Refiner weights evicted or spilled")
            return inventory(modules)
        receipt["resident_before"]=check_resident()
        receipt["load_seconds"]=time.perf_counter()-begun
        admit(driver_memory()["free_bytes"])
        torch.cuda.reset_peak_memory_stats()
        src=out/"input.glb";src.write_bytes(coarse)
        mesh=load_mesh(src,device="cuda")
        receipt["gpu_input_mesh"]=mesh_stats(mesh)
        if receipt["gpu_input_mesh"]!=gate["input_mesh"]:
            raise RuntimeError("Coordinate or topology mismatch on GPU input")
        image=Image.open(io.BytesIO(data)).convert("RGBA")
        host_stage("geometry_refine")
        begun=time.perf_counter()
        with observe_geometry(native,1536) as passes, attention_shared_state():
            refined=bridge.upscale(mesh,"direct3d_v3",level=1536,max_faces=0,reference_image=image,seed=42)
        torch.cuda.synchronize()
        receipt["generation_seconds"]=time.perf_counter()-begun
        receipt["geometry_passes"]=passes
        receipt["resident_after"]=check_resident()
        receipt["mesh"]=mesh_stats(refined)
        receipt["torch_allocated_peak_bytes"]=torch.cuda.max_memory_allocated()
        receipt["torch_reserved_peak_bytes"]=torch.cuda.max_memory_reserved()
        begun=time.perf_counter()
        host_stage("cpu_glb_export")
        result=mesh_to_glb(refined.to("cpu"))
        rec=coarse_info(result,512*(1<<20))
        (out/"result.glb").write_bytes(result)
        receipt["export_seconds"]=time.perf_counter()-begun
        receipt.update(status="passed",total_seconds=time.perf_counter()-t,
                       glb=rec,artifacts={"result.glb":rec["sha256"]})
        host_stage("artifact_commit")
        persist()
        return json.loads(json.dumps(receipt,allow_nan=False))
    except BaseException as exc:
        receipt.update(status="failed",error=str(exc),total_seconds=time.perf_counter()-t)
        persist();raise
    finally:
        if bridge is not None: bridge.release_vram()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--phase",choices=("cpu","gpu"),required=True)
    p.add_argument("--gpu",choices=GPUS,default=PRO,help="L40S is an explicit unvalidated Ada candidate")
    p.add_argument("--ram-gib",type=int,choices=(16,32),help="Soft host RAM request; fixed 64 GiB hard cap")
    for name in ("profile","workspace","run-id"):p.add_argument("--"+name,required=True)
    p.add_argument("--environment",default="main")
    for name in ("image","mesh","output"):p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--preflight",type=Path)
    p.add_argument("--execute",action="store_true")
    a=p.parse_args()
    validate_path_component(a.run_id)
    data=a.image.read_bytes(); coarse=a.mesh.read_bytes()
    spec=read_json(HERE/"model.direct3d.candidate.json");lock=read_json(HERE/"weight-lock.direct3d.json")
    check_spec(spec,lock)
    if not a.execute:
        print(json.dumps({"status":"plan","phase":a.phase,"gpu_profile":gpu_profile(a.gpu),"host_memory_request":host_memory_record(a.gpu,a.ram_gib),"source":SOURCE,"settings":SETTINGS,
                          "image":check_image(data),"coarse":coarse_info(coarse),"weight_bytes":sum(e["size"] for e in lock.values())}));return
    if a.output.exists() or a.output.with_suffix(a.output.suffix+".release.json").exists():
        raise FileExistsError(a.output)
    if any(os.getenv(k) for k in ("MODAL_TOKEN_ID","MODAL_TOKEN_SECRET","MODAL_SERVER_URL")):
        raise RuntimeError("Remove token/server overrides")
    os.environ.update(MODAL_PROFILE=a.profile,MODAL_ENVIRONMENT=a.environment)
    gpu=a.phase=="gpu"
    gate=read_json(a.preflight) if gpu and a.preflight else None
    if gpu:
        if not gate:raise RuntimeError("Matching CPU preflight required")
        validate_gate(gate,data,coarse,a.workspace,a.environment,lock,a.gpu)
    import modal
    from bounded_app import bounded_run
    from wangp_preflight import build_image
    from runtime.serving.modal_setup import model_mounts, model_volume
    from runtime.config.storage import volume_key
    from runtime.utils.files import download_volume_file
    if modal.Workspace.from_context().hydrate().name!=a.workspace:raise RuntimeError("Wrong workspace")
    image=build_image(HERE/"model.direct3d.candidate.json","xatlas","pixal3d",a.gpu).add_local_file(HERE/"direct3d_geometry.py",remote_path="/opt/direct3d_geometry.py",copy=False).add_local_file(HERE/"weights_audit.py",remote_path="/opt/weights_audit.py",copy=False)
    app=modal.App("direct3d-geometry-"+a.phase+"-"+a.run_id)
    from direct3d_geometry import preflight as remote_preflight, run_gpu as remote_gpu
    fn=app.function(image=image,gpu=a.gpu if gpu else None,cpu=8 if gpu else 4,
        memory=host_memory(a.gpu,a.ram_gib) if gpu else 8192,timeout=900 if gpu else 300,startup_timeout=240 if gpu else 300,
        min_containers=0,max_containers=1,buffer_containers=0,retries=0,scaledown_window=2,
        single_use_containers=True,volumes=model_mounts(spec),serialized=False)(remote_gpu if gpu else remote_preflight)
    with modal.enable_output(),bounded_run(app,a.output,environment_name=a.environment):
        print("APP_ID",app.app_id,"IMAGE_ID",image.object_id,flush=True)
        if gpu and gate["image_id"]!=image.object_id:raise RuntimeError("Image changed after CPU gate")
        call=fn.spawn(a.run_id,data,coarse,spec,lock,gate,a.gpu) if gpu else fn.spawn(data,coarse,spec,lock,a.gpu)
        print("CALL_ID",call.object_id,flush=True)
        try:
            result=call.get(timeout=1140 if gpu else 600)
        except BaseException:
            call.cancel(terminate_containers=True);raise
        result.update(app_id=app.app_id,call_id=call.object_id,image_id=image.object_id,workspace=a.workspace,environment=a.environment,host_memory_request=host_memory_record(a.gpu,a.ram_gib))
    if gpu:
        download_volume_file(model_volume(),volume_key(f"/model-results/direct3d-geometry/{a.run_id}/result.glb"),
            a.output.parent/(a.run_id+"-result.glb"),expected_sha256=result["artifacts"]["result.glb"],max_bytes=512*(1<<20),refuse_existing=True)
    atomic_json(a.output,result)
    print(json.dumps(result),flush=True)
if __name__=="__main__":
    main()

