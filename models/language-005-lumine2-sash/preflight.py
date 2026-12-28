"""Optional CPU-only image build and official import check; no model Volume or GPU."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import modal

from runtime.config.model_spec import validate
from runtime.serving.image_builder import build_image
from runtime.utils.files import read_json

SPEC = validate(read_json(Path(__file__).with_name("model.json")))
app = modal.App("language-005-lumine2-sash-cpu-preflight")


@app.function(image=build_image(SPEC, offline=True), cpu=1, memory=4096,
              min_containers=0, max_containers=1, scaledown_window=10,
              timeout=120, startup_timeout=180, retries=0,
              single_use_containers=True, serialized=False)
def check():
    import subprocess
    import torch

    if torch.cuda.is_available():
        raise RuntimeError("CPU preflight must not expose a GPU")
    subprocess.run([sys.executable, "-m", "sash.check_install", "--imports-only"],
                   check=True, timeout=90)
    return {"imports_only": True, "python": sys.version.split()[0],
            "torch": torch.__version__, "cuda_runtime": torch.version.cuda,
            "gpu_visible": False}


@app.local_entrypoint()
def main():
    import json

    print(json.dumps(check.remote(), ensure_ascii=False))
