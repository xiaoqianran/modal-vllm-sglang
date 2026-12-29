import hashlib
import json
import sys
from pathlib import Path
from wangp_runner import SOURCE, check_image
from runtime.utils.files import atomic_json, read_json

SETTINGS = dict(model_type="trellis2_shape", model_mode=3, num_inference_steps=12,
    guidance_scale=7.5, seed=42, batch_size=1, image_mode=1, video_prompt_type="I",
    prompt="Market diorama", prompt_enhancer="", remove_background_images_ref=1,
    custom_settings={"max_faces": 2000000, "max_tokens": 98304}, spatial_upsampling="",
    spatial_postprocessing_parameters={}, temporal_upsampling="trellis2_texture",
    temporal_postprocessing_parameters={"texture_resolution":1024,"texture_size":4096,
        "texture_max_faces":0,"texture_guidance":1.0})

def native_config_path(folder):
    path=Path(folder)/'wgp_config.json'
    path.parent.mkdir(parents=True,exist_ok=True)
    return path

def cached(spec, shared_spec, lock, *, audit=False):
    from runtime.config.model_cache import verify_cache
    roots, fp = verify_cache(spec, phase="trellis2_primary")
    shared, sfp = verify_cache(shared_spec, phase="trellis2_shared")
    files = {}
    for entry in lock:
        root = roots["model"] if entry["root"] == "primary" else shared["model"]
        path = root / entry["name"]
        if path.stat().st_size != entry["size"]:
            raise RuntimeError("Weight byte count mismatch: " + entry["name"])
        if audit:
            with path.open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != entry["sha256"]:
                    raise RuntimeError("Weight hash mismatch: " + entry["name"])
        files[entry["name"]] = entry["sha256"]
    return [roots["model"], shared["model"], shared["rembg"]], {"primary":fp,"shared":sfp,"files":files}

def preflight(data, spec, shared_spec, lock):
    import subprocess
    import torch
    from PIL import Image
    import io
    if torch.cuda.is_available() or torch.version.cuda != "13.0" or not torch.__version__.startswith("2.10.0"):
        raise RuntimeError("Wrong CPU or torch ABI")
    root=Path("/opt/wangp-src")
    if subprocess.check_output(["git","-C",str(root),"rev-parse","HEAD"],text=True).strip()!=SOURCE:
        raise RuntimeError("WanGP source mismatch")
    sys.path.insert(0,str(root))
    from shared.api import init
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        cfg=native_config_path(Path(td)/'runtime')
        if cfg.name!='wgp_config.json' or not cfg.parent.is_dir():
            raise RuntimeError('WanGP config path contract failed')
    from shared.mesh3d.glb import mesh_to_glb
    from models.trellis2.settings import MODEL_MODES, TEXTURE_SIZES
    preset=read_json(root/"profiles/trellis2_shape_presets/TRELLIS.2 Texture PBR.json")
    if preset["temporal_upsampling"]!="trellis2_texture" or not any(v==4096 for _,v in TEXTURE_SIZES):
        raise RuntimeError("Native preset mismatch")
    with Image.open(io.BytesIO(data)) as im:
        if im.mode!="RGBA" or im.getextrema()[3][0]==255:
            raise RuntimeError("RGBA foreground required")
    _,fingerprints=cached(spec,shared_spec,lock,audit=True)
    return {"status":"passed","source":SOURCE,"input":check_image(data),"settings":SETTINGS,
        "fingerprints":fingerprints,"gpu_tested":False}

def run_gpu(run_id, data, spec, shared_spec, lock, gate):
    import functools
    import shutil
    import subprocess
    import time
    import torch
    import modal
    from wangp_runner import source_configuration, inspect_glb, copy_native_preview, digest_file
    from runtime.config.storage import runtime_volume_name,VOLUME_VERSION
    roots,fp=cached(spec,shared_spec,lock)
    if fp!=gate["fingerprints"] or check_image(data)!=gate["input"] or gate["settings"]!=SETTINGS:
        raise RuntimeError("Preflight mismatch")
    hardware=subprocess.check_output(["nvidia-smi","--query-gpu=name,memory.total,compute_cap","--format=csv,noheader,nounits"],text=True).strip()
    if len(hardware.splitlines())!=1 or "RTX PRO 6000" not in hardware or not hardware.endswith("12.0"):
        raise RuntimeError("Wrong GPU: "+hardware)
    out=Path("/data/model-results/trellis2-native")/run_id
    out.mkdir(parents=True,exist_ok=False)
    ref=out/"reference.png"; ref.write_bytes(data)
    volume=modal.Volume.from_name(runtime_volume_name(),version=VOLUME_VERSION)
    receipt={"status":"running","source":SOURCE,"input":gate["input"],"settings":SETTINGS,"hardware":hardware,"events":[]}
    start=time.perf_counter()
    def persist():
        atomic_json(out/"receipt.json",receipt); volume.commit()
    def wrap(obj,name,label):
        old=getattr(obj,name)
        @functools.wraps(old)
        def call(*a,**kw):
            torch.cuda.synchronize(); t=time.perf_counter()
            result=old(*a,**kw)
            torch.cuda.synchronize()
            event={"stage":label,"seconds":time.perf_counter()-t}
            if label=="remesh" and len(a)>1: event["actual_shape_resolution"]=int(a[1])
            receipt["events"].append(event); print("STAGE",json.dumps(event),flush=True)
            return result
        setattr(obj,name,call)
    persist()
    try:
        root=Path("/opt/wangp-src"); sys.path.insert(0,str(root))
        from shared.api import init
        cfg=native_config_path("/tmp/trellis2-native")
        cfg.write_text(json.dumps(source_configuration(roots)))
        t=time.perf_counter()
        session=init(root=root,config_path=cfg,output_dir=out/"native",
            cli_args=["--offline","--attention","sdpa","--profile","1"],console_isatty=False)
        receipt["session_seconds"]=time.perf_counter()-t
        import wgp
        for name in ("trellis2_shape","trellis2_texture"):
            selection=wgp.get_model_filename(name,quantization="bf16",dtype_policy="bf16",submodel_no=1)
            if f"{name}_bf16.safetensors" not in str(selection):
                raise RuntimeError("Unexpected checkpoint "+str(selection))
        from models.trellis2 import trellis2_main
        wrap(wgp,"load_models","load_models")
        wrap(trellis2_main.model_factory,"_shapes","shape")
        wrap(trellis2_main.model_factory,"_texture","texture")
        wrap(trellis2_main,"remesh_surface","remesh")
        params=session.get_default_settings("trellis2_shape")
        params.update(SETTINGS,image_refs=[str(ref)])
        job=session.submit_task(params)
        for event in job.events.iter(timeout=0.5):
            if event.kind=="progress":
                value=event.data
                print("PROGRESS",getattr(value,"phase",""),getattr(value,"current_step",None),getattr(value,"total_steps",None),flush=True)
        result=job.result()
        if not result.success: raise RuntimeError("; ".join(str(x) for x in result.errors))
        files=[Path(p) for p in result.generated_files if str(p).lower().endswith(".glb")]
        if len(files)!=1 or not {"shape","texture"}.issubset({x["stage"] for x in receipt["events"]}):
            raise RuntimeError("Missing native stages or final GLB")
        dest=out/"result.glb"; shutil.copyfile(files[0],dest)
        copy_native_preview(files[0],out/"preview.png")
        receipt.update(status="passed",total_seconds=time.perf_counter()-start,
            peak_torch_allocated_bytes=torch.cuda.max_memory_allocated(),
            peak_torch_reserved_bytes=torch.cuda.max_memory_reserved(),
            glb=inspect_glb(dest,require_native_camera=False))
        receipt["artifacts"]={name:digest_file(out/name) for name in ("reference.png","result.glb","preview.png")}
        persist(); return receipt
    except BaseException as exc:
        receipt.update(status="failed",error=str(exc),total_seconds=time.perf_counter()-start)
        persist(); raise
