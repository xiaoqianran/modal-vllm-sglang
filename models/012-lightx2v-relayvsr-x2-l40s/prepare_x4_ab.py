import hashlib
import json
from pathlib import Path
import modal

REVISION = "751954dc8adf34aa1d636a39fc548b9089703c85"
ASSETS = {
    "wan.safetensors": (10066399024, "638acb6a27c17ba87b2e66a1770f17e61a99ad87cfff6fa3d3e05c2d57f2eb98"),
    "flash.safetensors": (127759784, "7b8b8c99275fd5c4501b0589cc7b4c4506456a5df83160ef4e207e147b30f714"),
}
app = modal.App("relayvsr-ab-x4-prepare-1228")
store = modal.Volume.from_name("model-store", create_if_missing=False, version=2)
image = modal.Image.debian_slim(python_version="3.11").uv_pip_install("huggingface_hub>=0.34,<2")

def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

@app.function(image=image, volumes={"/volume": store}, cpu=4, memory=8192, timeout=1200, startup_timeout=600, retries=0, min_containers=0, max_containers=1, scaledown_window=2)
def prepare():
    import time
    from huggingface_hub import hf_hub_download
    root = Path("/volume/sr-models/relayvsr-x4")
    root.mkdir(parents=True, exist_ok=True)
    outputs = []
    for name, (size, digest) in ASSETS.items():
        started = time.perf_counter()
        path = root / name
        cached = path.exists()
        if not cached:
            path = Path(hf_hub_download("kopper/RelayVSR", filename=name, revision=REVISION, local_dir=root))
        if path.stat().st_size != size or sha256(path) != digest:
            raise ValueError(f"Weight integrity mismatch: {name}. Existing cache retained.")
        outputs.append({"path": str(path), "bytes": size, "sha256": digest, "cached": cached, "seconds": round(time.perf_counter()-started,3)})
        print(json.dumps(outputs[-1]), flush=True)
        store.commit()
    return json.dumps({"repo": "kopper/RelayVSR", "revision": REVISION, "assets": outputs})

@app.local_entrypoint()
def main():
    print(prepare.remote())
