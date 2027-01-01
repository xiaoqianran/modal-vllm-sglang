"""Pinned native callables (no CLI subprocess, GUI, GPU-time network or texture stage)."""
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from contextlib import contextmanager
from runtime.serving.mesh_gpu import PRO,ADA,WAN_WHEELS,gpu_profile,audit_native_wheels,assert_torch_device,no_parameter_offload,forbid_runtime_extensions,attention_smoke,measure_host_memory,host_stage

from .common import CACHE, LOCK, MODELS, OUT, fingerprint, frame_evidence, inverse_frame, read_input, validate_mesh


def paths(model, fetch, *, cache_only=False):
    from huggingface_hub import hf_hub_download
    resolved = {}
    for repo in MODELS[model][1]:
        for name, spec in LOCK[repo]["files"].items():
            f = Path(hf_hub_download(repo, name, revision=LOCK[repo]["revision"], cache_dir=CACHE,
                                     local_files_only=cache_only or not fetch))
            if not f.is_file() or f.stat().st_size != spec["bytes"]:
                raise ValueError(f"Invalid cached file: {repo}/{name}")
            if fetch:
                with f.open("rb") as stream:
                    if hashlib.file_digest(stream, "sha256").hexdigest() != spec["sha256"]:
                        raise ValueError(f"SHA256 mismatch: {repo}/{name}")
            resolved[repo, name] = f
    return resolved


def hi3d_attention_probe():
    """Exercise the upstream entry that previously dereferenced the missing MMGP key."""
    import torch
    from mmgp import offload
    from shared.attention import attention_shared_state, sage_staged, pay_attention
    before = dict(offload.shared_state)
    with attention_shared_state(default_attention="sdpa"):
        if offload.shared_state.get("_attention") != "sdpa":
            raise RuntimeError("WanGP SDPA attention state was not established")
        # The actual sage_staged call was the first failing point in GPU conditioning.
        if sage_staged(torch.device("cpu"), 64, dtype=torch.float32, tokens=4, batch=1) is not None:
            raise RuntimeError("Unexpected staged CPU attention backend")
        q = torch.linspace(-1, 1, 256).reshape(1, 4, 1, 64)
        result = pay_attention([q.clone(), q.clone(), q.clone()])
        expected = torch.nn.functional.scaled_dot_product_attention(q.transpose(1, 2), q.transpose(1, 2), q.transpose(1, 2)).transpose(1, 2)
        torch.testing.assert_close(result, expected, atol=1e-5, rtol=1e-5)
    sentinel = object()
    if offload.shared_state.get("_attention", sentinel) != before.get("_attention", sentinel):
        raise RuntimeError("WanGP attention scope did not restore prior state")
    return {"passed": True, "mode": "sdpa", "CPU_shape": list(result.shape), "restored": True}


def setup(model):
    source = "/opt/wangp-src" if model == "hi3d" else "/opt/UltraShape"
    os.chdir(source)
    sys.path.insert(0, source)
    if model == "hi3d":
        from models.hi3d.hi3d_main import model_factory
        from mmgp import offload
        from shared.attention import attention_shared_state
        assert callable(model_factory.refine_mesh)
        with attention_shared_state(default_attention="sdpa"):
            if offload.shared_state.get("_attention") != "sdpa":
                raise RuntimeError("WanGP SDPA attention state was not established")
    else:
        import cubvh
        from flash_attn import flash_attn_varlen_func
        from ultrashape.pipelines import UltraShapePipeline
        from ultrashape.models.denoisers.dit_mask import RefineDiT
        assert callable(cubvh.sparse_marching_cubes) and callable(flash_attn_varlen_func)


@measure_host_memory
def preflight(model, png, mesh, ext, cached_only=False,gpu=PRO):
    import modal
    host_stage("abi_and_wheels")
    setup(model)
    native_audit=audit_native_wheels(gpu,WAN_WHEELS if model=="hi3d" else ("flash-attn","cubvh"),require_exact=("cubvh",) if model=="ultrashape" else ())
    attention_probe = hi3d_attention_probe() if model == "hi3d" else None
    host_stage("coarse_mesh_validation")
    _, geom = read_input(png, mesh, ext)
    if model == "ultrashape":
        # Reject inputs with no sharp edges BEFORE spending money on CUDA. Upstream samples them unconditionally.
        from ultrashape.surface_loaders import sharp_sample_pointcloud
        try:
            sharp_sample_pointcloud(geom, 1)
        except (ValueError, IndexError, FloatingPointError) as e:
            raise ValueError("Coarse mesh incompatible with UltraShape sharp-edge sampler") from e
    host_stage("weights_audit")
    files = paths(model, True, cache_only=cached_only)
    if model == "ultrashape":
        import torch
        # Inspect shapes without materializing 7.37 GB; avoid allocating a GPU if the packaged
        # conditioner is absent. Never load arbitrary Python objects from checkpoint files.
        state = torch.load(files["infinith/UltraShape", "ultrashape_v1.pt"], weights_only=True, map_location="meta", mmap=True)
        if not all(isinstance(state.get(k), dict) and state[k] for k in ("dit", "vae", "conditioner")):
            raise ValueError("Combined checkpoint missing mandatory state dictionaries")
        if not any(k.startswith("main_image_encoder.model.") for k in state["conditioner"]):
            raise ValueError("Combined checkpoint lacks embedded DINOv2 weights")
    if not cached_only:
        modal.Volume.from_name("model-store").commit()
    return {"phase": "cpu", "passed": True, "fingerprint": fingerprint(model,gpu),"gpu_profile":gpu_profile(gpu),"native_architecture_gate":native_audit, "input_geometry": validate_mesh(geom),
            "cached_only": cached_only, "weights_verified_bytes": sum(f.stat().st_size for f in files.values()),
            "attention_probe": attention_probe}


def hi3d_refine(model, mesh, img, seed):
    # The native runner otherwise leaves MMGP _attention undefined. Scope the official
    # context around image encoding and all refinement passes; SDPA keeps the BF16 baseline.
    from shared.attention import attention_shared_state
    with attention_shared_state(default_attention="sdpa"):
        return model.refine_mesh(mesh, img, level=1536, max_faces=0, steps=25, seed=seed)


@contextmanager
def observe_hi3d_resolutions(native):
    """Report the upstream voxel-budget adaptation; don't change it per GPU."""
    previous=native.adaptive_voxels
    passes=[]
    def observed(vertices,faces,resolution,budget,*args,**kwargs):
        voxels,frame=previous(vertices,faces,resolution,budget,*args,**kwargs)
        if int(frame.resolution)>int(resolution):
            raise RuntimeError("Hi3D returned an unexpected larger structure grid")
        passes.append({"requested_structure":int(resolution),"actual_structure":int(frame.resolution),
                       "actual_surface":int(frame.resolution)*8,"voxel_budget":int(budget),
                       "actual_voxels":len(voxels)})
        return voxels,frame
    native.adaptive_voxels=observed
    try:
        yield passes
        if [p["requested_structure"] for p in passes] != [64,128,192]:
            raise RuntimeError("Hi3D did not execute all native requested stages")
    finally:
        native.adaptive_voxels=previous


def hi3d(img, geom, files, seed,gpu=PRO):
    import torch
    import trimesh
    from models.hi3d import hi3d_main as native
    model_factory=native.model_factory
    from shared.mesh3d import Mesh
    from shared.utils import files_locator
    repo = "DeepBeepMeep/3D"
    transformers = [files[repo, f"hi3d_transformer_{k}_bf16.safetensors"] for k in (512, 1024)]
    files_locator.set_checkpoints_paths([str(transformers[0].parent)])
    host_stage("weights_load")
    model = model_factory([str(p) for p in transformers], "hi3d", "hi3d")
    for component in model.pipe().values():
        component.to("cuda")
    if gpu==ADA: no_parameter_offload(model.pipe().values())
    mesh = Mesh(torch.tensor(geom.vertices, dtype=torch.float32), torch.tensor(geom.faces, dtype=torch.long))
    torch.cuda.synchronize()
    loaded = time.perf_counter()
    host_stage("geometry_refine")
    with observe_hi3d_resolutions(native) as passes:
        result = hi3d_refine(model, mesh, img, seed)
    if gpu==ADA: no_parameter_offload(model.pipe().values())
    mesh = trimesh.Trimesh(result.vertices.detach().cpu().numpy(), result.faces.detach().cpu().numpy(), process=False)
    return mesh, loaded, {"method": "WanGP Frame.to_mesh in each pass; no axis permutation", "units": "input","resolution_passes":passes}


def ultrashape(img, geom, files, seed,gpu=PRO):
    import numpy as np
    import torch
    from omegaconf import OmegaConf
    from ultrashape.pipelines import UltraShapePipeline
    from ultrashape.surface_loaders import SharpEdgeSurfaceLoader
    from ultrashape.utils import voxelize_from_point, instantiate_from_config
    host_stage("weights_load")
    cfg = OmegaConf.load("configs/infer_dit_refine.yaml").model.params
    # DINOv2 lives in the combined checkpoint too. Initialize the exact architecture using
    # the locked config, then load strict conditioner state. Do not fetch DINO in the GPU.
    dino = cfg.conditioner_config.params.main_image_encoder.kwargs
    dino.config = json.loads(files["facebook/dinov2-large", "config.json"].read_text(encoding="utf8"))
    dino.pop("version")
    conditioner_spec = OmegaConf.to_container(cfg.conditioner_config, resolve=True)
    components = {}
    for key, config_key in (("vae", "vae_config"), ("dit", "dit_cfg"), ("conditioner", "conditioner_config")):
        components[key] = instantiate_from_config(conditioner_spec if key == "conditioner" else cfg[config_key])
    state = torch.load(files["infinith/UltraShape", "ultrashape_v1.pt"], weights_only=True, map_location="cpu")
    for key, obj in components.items():
        obj.load_state_dict(state[key], strict=True)
        obj.eval().to("cuda")
    del state
    if gpu==ADA: no_parameter_offload(components.values())
    components["vae"].enable_flashvdm_decoder()
    pipe = UltraShapePipeline(vae=components["vae"], model=components["dit"], conditioner=components["conditioner"],
                              scheduler=instantiate_from_config(cfg.scheduler_cfg),
                              image_processor=instantiate_from_config(cfg.image_processor_cfg))
    torch.cuda.synchronize()
    loaded = time.perf_counter()
    host_stage("geometry_refine")
    center, unit = inverse_frame(geom)
    loader = SharpEdgeSurfaceLoader(num_sharp_points=204800, num_uniform_points=204800)
    torch.manual_seed(seed)
    np.random.seed(seed % (2**32))
    surface = loader(geom.copy(), normalize_scale=.99).to("cuda", dtype=torch.float16)
    _, voxels = voxelize_from_point(surface[:, :, :3], 32768, resolution=cfg.vae_config.params.voxel_query_res)
    generator = torch.Generator("cuda").manual_seed(seed)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        result, _ = pipe(image=img, voxel_cond=voxels, generator=generator, box_v=1.0, mc_level=0.0,
                         octree_resolution=1024, num_inference_steps=50, num_chunks=8000)
    if gpu==ADA: no_parameter_offload(components.values())
    out = result[0]
    if out is None:
        raise RuntimeError("UltraShape extracted no surface")
    out.apply_scale(unit)
    out.apply_translation(center)
    return out, loaded, {"method": "undo upstream AABB normalization", "normalized_to_input_scale": unit,
                         "normalized_to_input_offset": center.tolist(), "axis_permutation": [0, 1, 2], "units": "input"}


@measure_host_memory
def run(model, png, mesh, ext, seed, run_id,gpu=PRO):
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    import modal
    import torch
    import trimesh
    assert_torch_device(torch,gpu)
    device=torch.cuda.get_device_name(0)
    if gpu==ADA: forbid_runtime_extensions()
    smoke=attention_smoke(torch,gpu,flash=True)
    setup(model)
    img, geom = read_input(png, mesh, ext)
    files = paths(model, False)
    dest = Path(OUT) / run_id
    dest.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode():
        result, loaded, frame = (hi3d if model == "hi3d" else ultrashape)(img, geom, files, seed,gpu)
    torch.cuda.synchronize()
    generated = time.perf_counter()
    host_stage("cpu_mesh_export_and_readback")
    shape = validate_mesh(result)
    frame.update(frame_evidence(geom, result))
    artifacts = {}
    for extension in ("glb", "ply"):
        f = dest / ("mesh." + extension)
        result.export(f)
        reloaded = trimesh.load(str(f), force="mesh", process=False)
        again = validate_mesh(reloaded)
        import numpy as np
        if (again["faces"] != shape["faces"] or not np.allclose(again["aabb"], shape["aabb"], atol=1e-5, rtol=1e-5)
                or not np.array_equal(result.faces, reloaded.faces) or not np.allclose(result.vertices, reloaded.vertices, atol=1e-5)):
            raise ValueError(f"{extension} geometry changed on reimport")
        with f.open("rb") as stream:
            artifacts[f.name] = {"bytes": f.stat().st_size, "sha256": hashlib.file_digest(stream, "sha256").hexdigest()}
    exported = time.perf_counter()
    host_stage("artifact_commit")
    modal.Volume.from_name("model-store").commit()
    return {"phase": "gpu", "passed": True, "actual_gpu": device, "arch": gpu_profile(gpu)["sm"],"gpu_profile":gpu_profile(gpu),"native_attention_smoke":smoke,"seed": seed,
            "frame": frame, "source_geometry": validate_mesh(geom), "geometry": shape, "artifacts": artifacts,
            "load_s": loaded-start, "refine_s": generated-loaded, "export_check_s": exported-generated,
            "commit_s": time.perf_counter()-exported, "peak_torch_alloc_bytes": torch.cuda.max_memory_allocated(),
            "peak_torch_reserved_bytes": torch.cuda.max_memory_reserved(), "texture": "none"}
