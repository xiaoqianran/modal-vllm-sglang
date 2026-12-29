"""Explicit opt-in CPU test of the hash-pinned community wheel recipe."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import modal
from runtime.serving.image_builder import build_image
from runtime.serving.lumine_wheel_check import check_wheels
from runtime.serving.lumine_recipe import wheel_spec
from runtime.utils.files import read_json

SPEC = read_json(Path(__file__).with_name("model.json"))

app = modal.App("lumine2-wheel-cpu-1229")
check = app.function(image=build_image(wheel_spec(SPEC), offline=True), cpu=1, memory=4096,
                     min_containers=0, max_containers=1, scaledown_window=10,
                     timeout=120, startup_timeout=180, retries=0,
                     single_use_containers=True, serialized=False)(check_wheels)

@app.local_entrypoint()
def main():
    import json
    result = check.remote()
    print(json.dumps(result, ensure_ascii=False))
    if not all(record['native_import'] for record in result['extensions'].values()):
        raise RuntimeError('One or more native CPU extension imports failed')
