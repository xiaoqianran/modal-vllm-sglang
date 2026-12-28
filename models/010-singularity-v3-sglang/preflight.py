"""Optional cached CPU-only native-validator probe, with no model transfer."""
import json
import os
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import modal
from benchmark import spec, require_region
from preflight_impl import preflight_remote
from runtime.serving.model_runtime import build_image
from runtime.serving.modal_setup import model_mounts

CONFIG = Path(__file__).with_name("model.candidate.json")
SPEC = spec(CONFIG)
REGION = require_region(os.environ.get("SINGULARITY_REGION", "ap-southeast"))
app = modal.App("preflight-021-singularity-v3-sglang")
image = build_image(SPEC, offline=True)
for name in ("benchmark.py", "preflight_impl.py", "model.candidate.json"):
    image = image.add_local_file(str(CONFIG.with_name(name)), "/opt/"+name, copy=False)
probe = app.function(image=image, cpu=2, memory=8192, timeout=180, region=REGION,
                     retries=0, max_containers=1, scaledown_window=2, serialized=False,
                     volumes=model_mounts(SPEC))(preflight_remote)


@app.local_entrypoint()
def main(execute: bool = False):
    if not execute:
        raise SystemExit("Explicit --execute required for CPU probe")
    print(json.dumps(probe.remote()), flush=True)
