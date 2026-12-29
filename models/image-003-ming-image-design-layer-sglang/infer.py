"""Call a deployed private SDK class and verify every returned layer."""
import argparse
import json
import hashlib
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from runtime.config.storage import volume_key
from runtime.serving.ming_layer import DEFAULT_RESOLUTION, MAX_LAYER, MAX_SOURCE, png_size, request_fields, source_size, validate_output_canvas
from runtime.utils.files import atomic_json, download_volume_file, read_json
from runtime.utils.outputs import validate_path_component


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--prompt", default="")
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--resolution", type=int, choices=(512, 1024), default=DEFAULT_RESOLUTION, help="Native working bucket; defaults to 1024, preserves input aspect")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--execute", action="store_true")
    a = p.parse_args()
    request_fields(a.prompt, a.layers, a.resolution, a.seed)
    if a.output.exists():
        raise FileExistsError(a.output)
    if not 0 < a.input.stat().st_size <= MAX_SOURCE:
        raise ValueError("Input PNG exceeds byte limit")
    source = a.input.read_bytes()
    input_size = source_size(source)
    if not a.execute:
        print("Local input valid; use --execute to call the deployed GPU service.")
        return
    import modal
    from runtime.serving.modal_setup import model_volume
    spec = read_json(Path(__file__).with_name("model.candidate.json"))
    model = modal.Cls.from_name(spec["app_name"], spec["modal_class"])()
    result = model.decompose.remote(source, a.prompt, a.layers, a.resolution, a.seed)
    if (result.get("model") != spec["model"] or result.get("revision") != spec["revision"]
            or result.get("source_sha256") != hashlib.sha256(source).hexdigest()
            or result.get("resolution") != a.resolution or result.get("seed") != a.seed):
        raise ValueError("SDK response identity does not match the request")
    base = result["path"]
    run = base.removeprefix("/model-results/ming-design-layer/")
    validate_path_component(run)
    if base != "/model-results/ming-design-layer/" + run or len(result["layers"]) != a.layers:
        raise ValueError("Invalid SDK layer receipt")
    a.output.mkdir(parents=True)
    volume = model_volume()
    for order, entry in enumerate(result["layers"], 1):
        name = f"layer_{order:02d}.png"
        if entry["order"] != order or entry["name"] != name or entry["mode"] != "RGBA":
            raise ValueError("Unexpected layer order")
        local = a.output / name
        download_volume_file(volume, volume_key(f"{base}/{name}"), local,
                             expected_sha256=entry["sha256"], kind="image",
                             refuse_existing=True, max_bytes=MAX_LAYER)
        dimensions = png_size(local.read_bytes(), rgba=True, limit=MAX_LAYER)
        if local.stat().st_size != entry["bytes"] or dimensions != (entry["width"], entry["height"]):
            raise ValueError("Layer metadata mismatch")
        validate_output_canvas(input_size, dimensions, a.resolution)
    atomic_json(a.output / "manifest.json", result)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
