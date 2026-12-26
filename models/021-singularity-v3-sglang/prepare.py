"""Region-constrained CPU-only shared HF cache preparation for one candidate."""
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from benchmark import spec, require_region
from runtime.config.storage import VOLUME_MOUNT
from runtime.serving.modal_setup import model_mounts, model_volume
import modal

REGION = require_region(os.environ.get("SINGULARITY_REGION", "ap-southeast"))
SPEC = spec()
app = modal.App("prepare-021-singularity-v3-sglang")
# Keep CPU prep independent; don't build the GPU runtime here.
image = (modal.Image.debian_slim(python_version="3.12")
         .uv_pip_install("huggingface-hub==2.4.0")
         .env({"PYTHONPATH": "/opt", "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1"})
         .add_local_dir(str(ROOT / "runtime"), "/opt/runtime", copy=False)
         .add_local_file(str(Path(__file__).with_name("benchmark.py")), "/opt/benchmark.py", copy=False)
         .add_local_file(str(Path(__file__).with_name("prepare_impl.py")), "/opt/prepare_impl.py", copy=False)
         .add_local_file(str(Path(__file__).with_name("model.candidate.json")), "/opt/model.candidate.json", copy=False))


@app.function(image=image, cpu=4, memory=8192, region=REGION, retries=0, timeout=1800,
              max_containers=1, volumes=model_mounts(SPEC))
def prepare():
    from benchmark import spec
    from prepare_impl import prepare_shared
    from runtime.serving.modal_setup import model_volume
    from pathlib import Path
    return prepare_shared(spec(Path("/opt/model.candidate.json")), model_volume())


@app.local_entrypoint()
def main(prepare_only: bool = False, execute: bool = False):
    if not (prepare_only and execute):
        raise SystemExit("CPU-only billable download requires --prepare-only --execute")
    import json
    print(json.dumps(prepare.remote()), flush=True)
