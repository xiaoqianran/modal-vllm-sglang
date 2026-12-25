"""Explicit gated model download. No GPU, no automatic license acceptance."""
import json
from pathlib import Path
import sys

import modal

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ideogram_contract import APP_NAME, ASSETS, MODEL_ROOT, REPO, REVISION, sha256_file

VOLUME = modal.Volume.from_name("model-store", create_if_missing=False, version=2)
app = modal.App("prepare-" + APP_NAME)
image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("huggingface_hub>=0.34,<2", "hf_xet")
         .env({"PYTHONPATH": "/opt/ideogram"})
         .add_local_dir(str(Path(__file__).resolve().parent), "/opt/ideogram", ignore=["__pycache__/**"]))


@app.function(image=image, volumes={"/volume": VOLUME},
              secrets=[modal.Secret.from_name("huggingface-secret", required_keys=["HF_TOKEN"])],
              cpu=4, memory=8192, timeout=7200, startup_timeout=600,
              retries=0, max_containers=1, scaledown_window=10)
def prepare_weights():
    from huggingface_hub import hf_hub_download

    MODEL_ROOT.mkdir(parents=True, exist_ok=True)
    receipt = {"repo": REPO, "revision": REVISION, "assets": {}}
    for name, (size, digest) in ASSETS.items():
        path = MODEL_ROOT / name
        if not path.is_file() or path.stat().st_size != size or sha256_file(path) != digest:
            path = Path(hf_hub_download(REPO, name, revision=REVISION,
                                        local_dir=str(MODEL_ROOT), token=True, force_download=path.is_file()))
            if path.stat().st_size != size or sha256_file(path) != digest:
                raise RuntimeError(f"Pinned asset integrity mismatch: {name}")
        receipt["assets"][name] = {"bytes": size, "sha256": digest}
    temp = MODEL_ROOT / "prepared.json.tmp"
    temp.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    temp.replace(MODEL_ROOT / "prepared.json")
    VOLUME.commit()
    return receipt


@app.local_entrypoint()
def main():
    print(json.dumps(prepare_weights.remote(), indent=2))
