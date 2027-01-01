"""BLIP-3D: free, dependency-light input and immutable weight contract."""
from __future__ import annotations

import hashlib
import io
import json
import struct
from pathlib import Path

SOURCE = "11c74fd38a1370fd15e35e29cda133c8564d1c40"
TRELLIS = "5565d240c4a494caaf9ece7a554542b76ffa36d3"
SERVICE = "3d-004-blip3d"
GPU = "RTX-PRO-6000"
TIMEOUT = 900
STARTUP = 240
MAX_IMAGES = 4
MAX_BYTES = 8 * 1024**2
LOCK = Path(__file__).with_name("weights.lock.json")


def contract(text, images, resolution, material, seed):
    if resolution not in (512, 1024) or material not in ("geometry", "pbr"):
        raise ValueError("Use 512/1024 and geometry/pbr")
    if type(seed) is not int or not 0 <= seed < 2**31:
        raise ValueError("Invalid seed")
    if (text is not None) == bool(images):
        raise ValueError("Choose exactly one of --text / --image")
    if text is not None and (not isinstance(text, str) or not text.strip() or len(text) > 2000):
        raise ValueError("Invalid text")
    if len(images) > MAX_IMAGES:
        raise ValueError("Supply at most four images")
    if images:
        from PIL import Image
        if len({hashlib.sha256(b).digest() for b in images}) != len(images):
            raise ValueError("Use distinct views, not the same image twice")
        for data in images:
            if len(data) > MAX_BYTES:
                raise ValueError("Image > 8 MiB")
            with Image.open(io.BytesIO(data)) as im:
                if im.format not in ("PNG", "JPEG", "WEBP") or max(im.size) > 4096 or min(im.size) < 64 or getattr(im, "n_frames", 1) != 1:
                    raise ValueError("Use static 64–4096px PNG/JPEG/WebP views")
                im.load()
                if im.mode == "RGBA" and im.getextrema()[3][1] == 0:
                    raise ValueError("Empty alpha mask")
    return dict(input_type="text" if text is not None else "image" if len(images) == 1 else "multiview",
                input_sha256=[hashlib.sha256(b).hexdigest() for b in (images or [text.encode()])],
                resolution=resolution, material=material, seed=seed)


def selection(resolution, material):
    if resolution not in (512, 1024) or material not in ("geometry", "pbr"):
        raise ValueError("Invalid profile")
    keys = {"ss_ema", "shape_ema"}
    if resolution == 1024:
        keys.add("shape_1024_ema")
    if material == "pbr":
        keys.add("tex_1024_ema" if resolution == 1024 else "tex_ema")
    lock = json.loads(LOCK.read_text(encoding="utf-8-sig"))
    lock["model"]["files"] = {n: v for n, v in lock["model"]["files"].items() if n.split("/")[0] in keys}
    # Upstream Pipeline loads the two TRELLIS.2 decoders even for geometry.
    return lock


def spec_for(resolution, material):
    lock = selection(resolution, material)
    def comp(name):
        d = lock[name]
        return dict(model=d["model"], revision=d["revision"], mode="hf",
                    allow_patterns=sorted(d["files"]), required_files=sorted(d["files"]))
    model = comp("model")
    name = f"blip3d-{resolution}-{material}"
    return dict(service=name, service_directory=SERVICE, app_name=name+"-cache",
                model=model.pop("model"), revision=model.pop("revision"), cache=model,
                model_storage="shared", volume_name="model-store", cache_directory="/data/models/"+name,
                hf_secret_name="huggingface-secret", gpu=GPU, cpu=4, memory=32768,
                kind="mesh", operation="i2mesh", image="debian_slim", python_version="3.11",
                timeout=TIMEOUT, startup_timeout=STARTUP, scaledown_window=2, max_containers=1,
                memory_snapshot="off", uv_packages=["uv"], research_only=True,
                components={k: comp(k) for k in lock if k != "model"})


def wire_signature():
    base = Path(__file__).parent
    h = hashlib.sha256()
    for name in ("weights.lock.json", "blip_contract.py", "blip_worker.py", "acceptance.py", "native-wheels.txt"):
        h.update(name.encode()); h.update((base / name).read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()


def check_glb(path, material):
    """Require indexed triangle geometry and actual embedded color + packed MR textures."""
    import numpy as np
    import trimesh
    from PIL import Image
    data = Path(path).read_bytes()
    if not (32 <= len(data) <= 384 * 1024**2) or struct.unpack_from("<4sII", data) != (b"glTF", 2, len(data)):
        raise ValueError("Invalid GLB header/size")
    jl, kind = struct.unpack_from("<II", data, 12)
    if kind != 0x4E4F534A or 20 + jl + 8 > len(data): raise ValueError("Missing glTF JSON")
    doc = json.loads(data[20:20+jl]); bl, bt = struct.unpack_from("<II", data, 20+jl)
    buf = memoryview(data)[28+jl:]
    if bt != 0x004E4942 or bl != len(buf) or any("uri" in b for b in doc["buffers"]):
        raise ValueError("GLB must be self contained")
    sc = trimesh.load(io.BytesIO(data), file_type="glb", force="scene", process=False)
    triangles = 0
    for mesh in sc.geometry.values():
        v, f = mesh.vertices, mesh.faces
        if not (len(v) >= 3 and len(f) and f.shape[1] == 3 and np.isfinite(v).all()
                and f.min() >= 0 and f.max() < len(v) and np.any(mesh.area_faces > 0)):
            raise ValueError("Invalid triangle geometry")
        triangles += len(f)
    if not triangles: raise ValueError("Empty mesh")
    texture_sizes = {}
    if material == "pbr":
        for m in doc["meshes"]:
            for p in m["primitives"]:
                if "TEXCOORD_0" not in p["attributes"]: raise ValueError("No UV")
                mat = doc["materials"][p["material"]]["pbrMetallicRoughness"]
                for key in ("baseColorTexture", "metallicRoughnessTexture"):
                    t = doc["textures"][mat[key]["index"]]
                    src = t.get("source", t.get("extensions", {}).get("EXT_texture_webp", {}).get("source"))
                    im = doc["images"][src]; v = doc["bufferViews"][im["bufferView"]]
                    start, length = v.get("byteOffset", 0), v["byteLength"]
                    if v.get("buffer", 0) != 0 or start < 0 or length <= 0 or start+length > len(buf):
                        raise ValueError("Invalid embedded texture")
                    with Image.open(io.BytesIO(buf[start:start+length])) as img:
                        img.load()
                        if min(img.size) < 2: raise ValueError("Empty PBR texture")
                        texture_sizes[key] = list(img.size)
    return dict(triangles=triangles, textures=texture_sizes, bytes=len(data),
                sha256=hashlib.sha256(data).hexdigest())
