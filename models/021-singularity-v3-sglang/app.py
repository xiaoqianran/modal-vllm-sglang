"""Explicit one-shot Modal benchmark; not a production deployment entry."""
import json
import os
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from benchmark import spec, run, require_region
from runtime.config.model_cache import verify_cache
from runtime.serving.model_runtime import build_image
from runtime.serving.modal_setup import model_mounts, model_volume
from runtime.config.storage import volume_key
from runtime.utils.files import atomic_json, download_volume_file
from runtime.utils.outputs import validate_path_component
import modal

CONFIG = Path(__file__).with_name("model.candidate.json")
SPEC = spec(CONFIG)
REGION = require_region(os.environ.get("SINGULARITY_REGION", "ap-southeast"))
APP_NAME = SPEC["app_name"]
app = modal.App(APP_NAME)
image = (build_image(SPEC, offline=True)
         .add_local_file(str(CONFIG), "/opt/model.candidate.json", copy=False)
         .add_local_file(str(Path(__file__).with_name("benchmark.py")), "/opt/benchmark.py", copy=False))


@app.function(image=image, gpu=SPEC["gpu"], memory=SPEC["memory"], cpu=SPEC["cpu"],
              timeout=SPEC["timeout"], max_containers=1, retries=0, region=REGION,
              volumes=model_mounts(SPEC))
def render_once(prompt: str, reference_png: bytes, run_id: str):
    from benchmark import spec, run
    from pathlib import Path
    from runtime.config.model_cache import verify_cache
    from runtime.serving.modal_setup import model_volume
    from runtime.utils.files import atomic_json
    from runtime.utils.outputs import validate_path_component
    import tempfile
    import time
    from runtime.telemetry.sampler import ResourceMonitor
    validate_path_component(run_id)
    started = time.perf_counter()
    config = spec(Path("/opt/model.candidate.json"))
    paths, fingerprint = verify_cache(config, phase="candidate_gpu_start")
    destination = Path("/data/model-results/singularity-v3-sglang") / run_id
    destination.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory() as directory:
        source = Path(directory) / "reference.png"
        source.write_bytes(reference_png)
        monitor = ResourceMonitor(interval=2)
        monitor.start()
        try:
            receipt = run(config, paths, prompt, source, destination / "video.mp4")
            receipt["resources"] = monitor.snapshot()
        finally:
            monitor.stop()
    receipt.update(cache_fingerprint=fingerprint, region_requested=REGION,
                   region_reported=os.getenv("MODAL_REGION"), gpu_function_seconds=time.perf_counter()-started)
    atomic_json(destination / "receipt.json", receipt)
    model_volume().commit()
    return receipt


@app.local_entrypoint()
def main(reference: str, prompt_file: str, output: str, run_id: str, execute: bool = False):
    if not execute:
        raise SystemExit("Explicit --execute required; run is billable")
    validate_path_component(run_id)
    target = Path(output)
    if target.exists():
        raise FileExistsError("Refusing to overwrite local benchmark output")
    reference_path = Path(reference)
    prompt = Path(prompt_file).read_text(encoding="utf-8").strip()
    receipt = render_once.remote(prompt, reference_path.read_bytes(), run_id)
    target.mkdir(parents=True)
    volume = model_volume()
    download_volume_file(volume, volume_key(f"/model-results/singularity-v3-sglang/{run_id}/video.mp4"),
                         target / "video.mp4", expected_sha256=receipt["video_sha256"],
                         kind="video", refuse_existing=True, max_bytes=512*1024*1024)
    atomic_json(target / "receipt.json", receipt)
    print(json.dumps(receipt), flush=True)
