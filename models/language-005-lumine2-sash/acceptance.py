"""Explicit one-GPU native SASH benchmark (synthetic frame, no input execution)."""
from pathlib import Path
import json
import os
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import modal
from runtime.config.catalog import catalog
from runtime.config.model_spec import validate
from runtime.serving.image_builder import build_image
from runtime.serving.modal_setup import model_mounts
from runtime.serving.lumine_acceptance_bench import acceptance
from runtime.utils.files import read_json

profile = os.environ.get("LUMINE_ACCEPTANCE_PROFILE", "sash-portable")
if profile not in {"sash-portable", "sash-source", "sash-wheels"}:
    raise ValueError("Choose an explicit SASH profile")
row = catalog("language-005", profile=profile)
config = ROOT / "models" / row["directory"] / row["manifest"]
spec = validate(read_json(config))
app = modal.App("lumine2-sash-pro6000-single-acceptance")
check = app.function(
    image=build_image(spec, offline=True).add_local_file(str(config), "/opt/model.json", copy=False),
    gpu="RTX-PRO-6000", cpu=4, memory=32768, min_containers=0,
    max_containers=1, buffer_containers=0, scaledown_window=10,
    startup_timeout=900, timeout=1800, retries=0,
    single_use_containers=True, serialized=False, volumes=model_mounts(spec),
)(acceptance)

@app.local_entrypoint()
def main(output: str = "lumine-acceptance.json"):
    destination = Path(output)
    if destination.exists():
        raise FileExistsError(destination)
    result = json.loads(check.remote())
    destination.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    if not result["ok"]:
        raise RuntimeError("Native SASH acceptance did not pass; see result")
