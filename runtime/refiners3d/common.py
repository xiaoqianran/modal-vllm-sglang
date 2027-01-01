"""Offline plan, constraints and input/output contracts shared by both refiners."""
import hashlib
import io
import json
from pathlib import Path
from runtime.serving.mesh_gpu import PRO,gpu_profile

ROOT = Path(__file__).resolve().parent
WAN = "2f8de1aa48df28b53c6e7b0a775895307c83e584"
ULTRA = "5e8dcef05df101ab00ab6cd5fdd0ed0c74fbca66"
CUBVH = "de1badf89b54975d407c42a02a47d41fa149e486"
LOCK = json.loads((ROOT / "weights.json").read_text(encoding="utf8"))
MODELS = {
    "hi3d": (WAN, ["DeepBeepMeep/3D"], {"resolution": 1536, "steps_per_pass": 25, "passes": 3, "dtype": "BF16 DiTs; native encoder and decoder dtypes"}),
    "ultrashape": (ULTRA, ["infinith/UltraShape", "facebook/dinov2-large"], {"octree": 1024, "steps": 50, "latents": 32768, "chunk": 8000, "scale": 0.99, "dtype": "upstream BF16 autocast"}),
}
CACHE = "/data/inference/shared-hf/hub"
OUT = "/data/inference/model-results/mesh-refiners"
GPU_LIMIT = 900
MAX_MESH = 128 << 20
MAX_IMAGE = 20 << 20


def sha(data):
    return hashlib.sha256(data).hexdigest()


def plan(model,gpu=PRO):
    code, repos, quality = MODELS[model]
    locks = {r: LOCK[r] for r in repos}
    # Bind CPU receipts to the exact adapter/recipe and weight manifest.
    adapter = hashlib.sha256()
    for path in sorted(ROOT.glob("*.py")):
        adapter.update(path.name.encode() + b"\0" + path.read_text(encoding="utf8").replace("\r\n", "\n").encode())
    return {"model": model, "source": code, "weights": locks,
            "download_bytes": sum(v["bytes"] for r in locks.values() for v in r["files"].values()),
            "adapter": adapter.hexdigest(), "quality": quality, "gpu_s_max": GPU_LIMIT, "gpu":gpu,"gpu_profile":gpu_profile(gpu),
            "compute_region": "us" if model == "ultrashape" else None,
            "native_result": "untextured triangle mesh", "status": "candidate"}


def fingerprint(model,gpu=PRO):
    return sha(json.dumps(plan(model,gpu), sort_keys=True).encode())


def read_input(image, mesh, ext):
    import numpy as np
    import trimesh
    from PIL import Image
    if len(image) > MAX_IMAGE or len(mesh) > MAX_MESH or ext not in {"ply", "glb"}:
        raise ValueError("Use an embedded local GLB or PLY <=128 MiB and RGBA PNG <=20 MiB")
    src = Image.open(io.BytesIO(image))
    if src.format != "PNG" or src.mode != "RGBA" or max(src.size) > 4096:
        raise ValueError("Expected original RGBA PNG, max side 4096 (no automatic matting)")
    lo, hi = src.getchannel("A").getextrema()
    if lo == 255 or hi == 0:
        raise ValueError("Transparent background and visible foreground are required")
    obj = trimesh.load(io.BytesIO(mesh), file_type=ext, force="mesh", process=False)
    validate_mesh(obj)
    # Strip any legacy materials. No external references, axis inference or vertex reorder.
    return src.copy(), trimesh.Trimesh(np.array(obj.vertices), np.array(obj.faces), process=False)


def validate_mesh(obj):
    import numpy as np
    v, f = np.asarray(obj.vertices), np.asarray(obj.faces)
    if (v.ndim != 2 or v.shape[1] != 3 or len(v) < 3 or f.ndim != 2 or f.shape[1] != 3
        or not len(f) or not np.isfinite(v).all() or f.min() < 0 or f.max() >= len(v)
        or float(np.ptp(v, axis=0).max()) <= 0 or not np.isfinite(obj.area) or obj.area <= 0):
        raise ValueError("Invalid or empty triangle geometry")
    return {"vertices": len(v), "faces": len(f), "aabb": obj.bounds.tolist()}


def inverse_frame(coarse, scale=0.99):
    import numpy as np
    bounds = coarse.bounds
    return bounds.mean(axis=0), float(np.max(bounds[1] - bounds[0]) / (2 * scale))


def frame_evidence(source, result):
    """Coarse sanity bound, not geometric accuracy or proof of orientation."""
    import numpy as np
    box, out = np.asarray(source.bounds), np.asarray(result.bounds)
    side = float(np.ptp(box, axis=0).max())
    offset = float(np.linalg.norm(out.mean(axis=0) - box.mean(axis=0)) / side)
    ratio = float(np.ptp(out, axis=0).max() / side)
    if offset > .25 or not .5 <= ratio <= 1.5:
        raise ValueError(f"Refiner output left the input frame: center drift={offset:.3f}, size ratio={ratio:.3f}")
    return {"center_drift_relative": offset, "longest_side_ratio": ratio}


def checked_gate(receipt, expected):
    if any(receipt.get(k) != v for k, v in expected.items()) or receipt.get("phase") != "cpu" or receipt.get("passed") is not True:
        raise ValueError("CPU preflight receipt missing/stale/different account, model or input")
