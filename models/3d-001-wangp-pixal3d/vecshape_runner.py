"""Isolated official VecShape pipeline; no change to its numerical model or loading policy."""
from pathlib import Path
import argparse
import json
import os
import subprocess
import sys
import time

VECSHAPE_SOURCE = "d92b1cb522ff1b5979ffd671cdbc343807f21bc4"
VECSHAPE_DEFAULTS = {"num_latents":4096,"steps":50,"guidance_scale":5.0,"training_timesteps":1000}
VECSHAPE_GRID = {"resolution":512,"min_resolution":63,"tiles_per_axis":4,"query_budget":10000,"spatial_bins":6,"bounds":1.01,"band_width":0.95,"iso_level":0.0}
SOURCE_ROOT = "/opt/vecshape-src"
DEPS_ROOT = "/opt/vecshape-deps"

def install_commands():
    return [
      "git init /opt/vecshape-src && cd /opt/vecshape-src && git remote add origin https://github.com/DreamTechAI/VecShape.git && "
      f"git fetch --depth 1 origin {VECSHAPE_SOURCE} && git checkout --detach FETCH_HEAD && test $(git rev-parse HEAD) = {VECSHAPE_SOURCE}",
      # Isolate version conflicts (WanGP requires Transformers 4.54, scikit-image >=0.26).
      # Reuse the same precompiled torch/torchvision/FlashAttention ABI.
      "uv pip install --target /opt/vecshape-deps --only-binary=:all: --no-deps "
      "transformers==4.57.6 tokenizers==0.22.2 scikit-image==0.25.2 "
      "trimesh==4.9.0 pyfqmr==0.5.0 kornia==0.8.2 kornia-rs==0.1.10 "
      "opencv-python-headless==4.12.0.88",
    ]

def run_child(args):
    env=os.environ.copy()
    env["PYTHONPATH"]=DEPS_ROOT+":"+SOURCE_ROOT
    env.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1")
    subprocess.run([sys.executable,"/opt/vecshape_runner.py",*map(str,args)], env=env,check=True)

def verify_config(weights):
    index=json.loads((weights/"model_index.json").read_text())
    if index["sampling"]!=VECSHAPE_DEFAULTS:
        raise RuntimeError("VecShape official sampling config mismatch")
    if index["conditioning"]!={"model":"facebook/dinov2-large","image_size":518}:
        raise RuntimeError("VecShape conditioning mismatch")
    vae=json.loads((weights/"vae_decoder/config.json").read_text())
    if vae["mesh"]!=VECSHAPE_GRID:
        raise RuntimeError("VecShape official decoder config mismatch")
    return index

def main():
    p=argparse.ArgumentParser()
    p.add_argument("phase",choices=("preflight","gpu"))
    p.add_argument("weights",type=Path)
    p.add_argument("dinov2",type=Path)
    p.add_argument("reference",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("receipt",type=Path)
    args=p.parse_args()
    import importlib.metadata as md
    import torch
    import numpy as np
    from PIL import Image
    import cv2
    from transformers import AutoConfig,AutoModel
    from skimage.measure import marching_cubes
    import trimesh, pyfqmr, kornia
    from vecshape import VecShapePipeline
    from vecshape.models import VecSetDiT,ShapeVAEDecoder
    from vecshape.utils.image import prepare_image
    from safetensors import safe_open
    if subprocess.check_output(["git","-C",SOURCE_ROOT,"rev-parse","HEAD"],text=True).strip()!=VECSHAPE_SOURCE:
        raise RuntimeError("VecShape source mismatch")
    index=verify_config(args.weights)
    versions={n:md.version(n) for n in ("torch","torchvision","flash-attn","transformers","tokenizers","scikit-image","trimesh","pyfqmr","kornia","opencv-python-headless")}
    receipt={"source":VECSHAPE_SOURCE,"sampling":index["sampling"],"grid":VECSHAPE_GRID,"versions":versions,
             "precision":"official DiT FP16 linear / original norm&decoder / CUDA FP16 autocast",
             "target_faces":None,"seed":42}
    if args.phase=="preflight":
        if torch.cuda.is_available(): raise RuntimeError("Expected CPU-only gate")
        # Exact checkpoint key and shape validation, without allocating the model's tensors.
        checks={}
        for name,cls,cfg in (
            ("dit",VecSetDiT,json.loads((args.weights/"dit/config.json").read_text())),
            ("vae_decoder",ShapeVAEDecoder,json.loads((args.weights/"vae_decoder/config.json").read_text())["architecture"]),
        ):
            with torch.device("meta"): m=cls(**cfg)
            expected=m.state_dict()
            with safe_open(args.weights/name/"model.safetensors",framework="pt",device="cpu") as f:
                if set(f.keys())!=set(expected) or any(tuple(f.get_slice(k).get_shape())!=tuple(v.shape) for k,v in expected.items()):
                    raise RuntimeError("Official weight shapes mismatch: "+name)
                checks[name]={"tensors":len(expected),"dtypes":sorted(set(f.get_slice(k).get_dtype() for k in expected))}
        config=AutoConfig.from_pretrained(args.dinov2,local_files_only=True)
        with torch.device("meta"): model=AutoModel.from_config(config)
        with safe_open(args.dinov2/"model.safetensors",framework="pt",device="cpu") as f:
            if not len(f.keys()): raise RuntimeError("DINOv2 weights empty")
        image=Image.open(args.reference)
        if image.mode!="RGBA": raise RuntimeError("RGBA reference required")
        def no_rembg(_): raise RuntimeError("RGBA must bypass remover")
        pixels=prepare_image(image,"cpu",index["conditioning"],no_rembg)
        if tuple(pixels.shape)!=(1,3,1024,1024): raise RuntimeError("Unexpected reference preprocessing")
        receipt.update(status="passed",checkpoint_headers=checks,encoder_model_type=config.model_type,
                       gpu_tested=False)
    else:
        if torch.cuda.get_device_capability(0)!=(12,0): raise RuntimeError("Expected SM120")
        # Validate the actual native FlashAttention wheel prior to full work.
        from flash_attn import flash_attn_func
        q=torch.zeros((1,4,1,64),device="cuda",dtype=torch.float16)
        if not torch.isfinite(flash_attn_func(q,q,q)).all(): raise RuntimeError("FlashAttention CUDA smoke failed")
        torch.cuda.synchronize()
        start=time.perf_counter()
        pipeline=VecShapePipeline.from_pretrained(args.weights,local_files_only=True).to("cuda")
        # Only the pinned DINOv2 file location changes, not its architecture or weights.
        pipeline.vision={**pipeline.vision,"model":str(args.dinov2)}
        receipt["load_seconds"]=time.perf_counter()-start
        begin=time.perf_counter()
        stage_times={}
        def time_method(obj,name):
            old=getattr(obj,name)
            def wrap(*a,**kw):
                torch.cuda.synchronize(); t=time.perf_counter()
                result=old(*a,**kw)
                torch.cuda.synchronize(); stage_times[name]=time.perf_counter()-t
                return result
            setattr(obj,name,wrap)
        time_method(pipeline.grid,"sample")
        time_method(pipeline.grid,"extract")
        mesh=pipeline(image=str(args.reference),seed=42)
        torch.cuda.synchronize()
        if not np.isfinite(mesh.vertices).all() or not len(mesh.faces): raise RuntimeError("Invalid VecShape output")
        receipt.update(status="passed",seconds=time.perf_counter()-begin,faces=len(mesh.faces),vertices=len(mesh.vertices),
                       bounds=[mesh.vertices.min(0).tolist(),mesh.vertices.max(0).tolist()],phase_seconds=stage_times)
        begin_export=time.perf_counter()
        mesh.save_obj(args.output)
        receipt["export_seconds"]=time.perf_counter()-begin_export
    args.receipt.write_text(json.dumps(receipt))
    print("VECSHAPE "+json.dumps(receipt),flush=True)

if __name__=="__main__":main()
