"""Fair, bounded image profile smoke. Offline unless --execute is explicit."""
import argparse
import hashlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from uuid import uuid4

from PIL import Image, ImageDraw

from runtime.config.catalog import catalog
from runtime.config.model_cache import component_specs
from runtime.config.model_spec import ROOT, validate
from runtime.config.storage import runtime_volume_name
from runtime.tasks.artifacts import read_image
from runtime.tasks.job_client import remote_cache_fingerprint
from runtime.tasks.task_identity import intent_digest
from runtime.tasks.task_spec import prepare, result_prefix
from runtime.utils.files import atomic_json, read_json

SELECTORS = ("024", "025")
PROMPTS = {
    "024": "A single red ceramic teacup in profile. RGBA image with an alpha channel, fully transparent outside the object, no shadow, no floor, no lettering.",
    "025": "Studio product photograph of a single red glazed ceramic teacup on an ivory matte table. The cup occupies the central third of the square canvas, viewed in profile with its handle pointing right. The wide cylindrical bowl has a softly rounded lip and a short pedestal foot. The glaze has subtle terracotta gradients and a gentle glossy highlight on the left. Behind the cup is an uninterrupted pale cream wall; the scene contains no people, text, labels or other objects. Soft diffused light enters from the upper left and casts a delicate contact shadow on the table.",
}
EDIT_PROMPT = "Change the red cup to cobalt blue. Keep its silhouette, handle, central position, and background unchanged. The finished cup is cobalt blue with the same broad rounded ceramic body and the simple outline handle on the right. Preserve the minimal studio composition and keep all the surrounding space unchanged."
NORMAL_PROMPT = "A red ceramic cup on a wooden table beside a window, pale morning light, continuous cream wall, an opaque ordinary studio photograph, no text."


def paired_specs(selector, sglang_profile="sglang"):
    specs = []
    for engine in (sglang_profile, "vllm"):
        row = catalog(selector, profile=engine)
        specs.append(validate(read_json(ROOT / "models" / row["directory"] / row["manifest"])))
    for key in ("model", "revision", "cache_directory", "gpu", "cpu", "memory",
                "model_storage", "memory_snapshot", "operations", "options"):
        if specs[0][key] != specs[1][key]:
            raise ValueError(f"Unmatched comparison setting: {key}")
    if component_specs(specs[0]) != component_specs(specs[1]):
        raise ValueError("Profiles must use identical weight components")
    return specs


def reference_png(selector):
    """Entirely original cup illustration; byte-identical reference across engines."""
    image = Image.new("RGBA" if selector == "024" else "RGB", (1024, 1024),
                      (0, 0, 0, 0) if selector == "024" else "ivory")
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((245, 300, 735, 725), radius=120, fill="maroon")
    draw.ellipse((680, 385, 865, 603), outline="maroon", width=50)
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


def cases(selector, spec, reference):
    params = {"size": "1024x1024", "num_inference_steps": spec["defaults"]["num_inference_steps"]}
    first = dict(id="first", operation="t2i", prompt=PROMPTS[selector], seed=42, params=params)
    edit = dict(id="edit", operation="i2i", prompt=EDIT_PROMPT, seed=43,
                params=params, image_artifact=reference)
    warm = ([{**first, "id": "normal", "prompt": NORMAL_PROMPT, "seed": 44}]
            if selector == "024" else [{**first, "id": f"warm-{i+1}"} for i in range(3)])
    return [first, edit, *warm]


def validate_comparison(selector, specs, ref):
    payloads = [[prepare(s, item)[0] for item in cases(selector, s, ref)] for s in specs]
    # Qwen has different parameter spelling. In both engines CFG=1/no negative prompt.
    normalized = [{k: v for k, v in row.items() if k != "true_cfg_scale"} for row in payloads[1]]
    if normalized != payloads[0] or any(p.get("true_cfg_scale", 1.0) != 1.0 for p in payloads[1]):
        raise ValueError("Unmatched comparison payloads")
    return dict(model=specs[0]["model"], revision=specs[0]["revision"], gpu=specs[0]["gpu"],
                services=[s["service"] for s in specs], reference=ref, payloads=payloads,
                budget_seconds_per_app=600, calls_per_app=len(payloads[0]),
                timing="SDK round trip including publication; direct HTTP baseline is not identical timing")


def measure(call, deadline):
    remaining = deadline - perf_counter()
    if remaining <= 0:
        raise TimeoutError("Comparison budget exhausted")
    future = call()
    try:
        return future.get(timeout=max(0, deadline - perf_counter()))
    except BaseException:
        # Ephemeral app only: never retry ambiguous generation or touch production.
        try:
            future.cancel(terminate_containers=True)
        except Exception:
            pass  # Preserve the original exception. App exit also stops its containers.
        raise


def inspect_image(blob):
    with Image.open(io.BytesIO(blob)) as image:
        image.load()
        if image.format != "PNG" or image.size != (1024, 1024):
            raise RuntimeError("Expected real 1024x1024 PNG")
        if not any(lo != hi for lo, hi in image.convert("RGB").getextrema()):
            raise RuntimeError("Uniform output")
        row = dict(format=image.format, mode=image.mode, size=list(image.size))
        if "A" in image.getbands():
            alpha = image.getchannel("A")
            row.update(alpha_extrema=list(alpha.getextrema()),
                       near_transparent_fraction=sum(alpha.histogram()[:6]) / (1024 * 1024))
        return row


def run_profile(selector, original, fingerprint, project, ref, volume, root):
    from runtime.serving.model_runtime import create_app

    spec = validate({**original, "app_name": "compare-" + original["service"] + "-" + uuid4().hex[:8],
                     "timeout": 600, "startup_timeout": 600, "min_containers": 0,
                     "max_containers": 1, "max_inputs": 1, "target_inputs": 1, "buffer_containers": 0})
    spec_hash = intent_digest(spec)
    started = perf_counter()
    deadline = started + 600
    output = root / original["service"]
    output.mkdir()
    report = {"service": original["service"], "status": "incomplete",
              "app": spec["app_name"], "inputs": cases(selector, spec, ref), "results": []}
    try:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "model.json"
            path.write_text(json.dumps(spec), encoding="utf8")
            app, cls = create_app(path)
            with app.run():
                model = cls()
                ready_at = perf_counter()
                info = measure(model.deployment_info.spawn, deadline)
                if info["spec_hash"] != spec_hash or info["cache_fingerprint"] != fingerprint:
                    raise RuntimeError("Unexpected runtime or cache identity")
                report.update(ready_rpc_seconds=perf_counter()-ready_at,
                              engine_startup_seconds=info["engine_initialization_seconds"],
                              app_ready_seconds=perf_counter()-started,
                              cache_fingerprint=fingerprint, container=info["container_id"])
                atomic_json(output / "report.json", report)
                for item in report["inputs"]:
                    prefix = result_prefix(spec, project, "001", item["operation"])
                    stamp = perf_counter()
                    record = measure(lambda: model.generate_one.spawn(item, prefix, fingerprint, spec_hash), deadline)
                    elapsed = perf_counter() - stamp
                    if record.get("status") != "completed":
                        raise RuntimeError("Missing durable inference receipt")
                    actual = {"path": prefix + "/" + record["file"], "size": record["bytes"],
                              "sha256": record["sha256"]}
                    image = read_image(actual, volume)
                    inspected = inspect_image(image)
                    (output / (item["id"] + ".png")).write_bytes(image)
                    report["results"].append({"id": item["id"], "sdk_seconds": elapsed,
                                              "artifact": actual, **inspected})
                    atomic_json(output / "report.json", report)
                final = measure(model.deployment_info.spawn, deadline)
                if final["container_id"] != info["container_id"]:
                    raise RuntimeError("Container changed during repeated requests")
                report["resources"] = final["resources"]
        report["status"] = "completed"
    finally:
        report["elapsed_seconds"] = perf_counter()-started
        atomic_json(output / "report.json", report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=SELECTORS)
    parser.add_argument("--engine", choices=("both", "sglang", "vllm"), default="both")
    parser.add_argument("--sglang-profile", choices=("sglang", "sglang-resident"), default="sglang")
    parser.add_argument("--reference", type=Path, help="Reuse exact existing PNG bytes, rather than regenerate fixture")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--execute", action="store_true", help="Explicit paid ephemeral GPU runs")
    args = parser.parse_args(argv)
    if args.model != "025" and args.sglang_profile == "sglang-resident":
        parser.error("Resident profile is available for FLUX only")
    specs = paired_specs(args.model, args.sglang_profile)
    if args.reference is None:
        png = reference_png(args.model)
    else:
        from runtime.utils.media import MAX_EDIT_IMAGE
        with args.reference.open("rb") as stream:
            png = stream.read(MAX_EDIT_IMAGE + 1)
        if not 0 < len(png) <= MAX_EDIT_IMAGE:
            parser.error("Invalid reference size")
        inspect_image(png)
    ref = {"path": "workflow-inputs/" + hashlib.sha256(png).hexdigest(),
           "sha256": hashlib.sha256(png).hexdigest(), "size": len(png)}
    plan = validate_comparison(args.model, specs, ref)
    selected = [i for i in range(2) if args.engine in ("both", ("sglang", "vllm")[i])]
    plan.update(selected_services=[specs[i]["service"] for i in selected],
                gpu_apps=len(selected), total_generation_calls=len(selected)*plan["calls_per_app"])
    print(json.dumps({**plan, "execute": args.execute, "engine": args.engine}), flush=True)
    if not args.execute:
        return
    if args.output is None:
        parser.error("--execute requires a new --output directory")
    import modal
    from orchestration.input_store import stage_input
    from orchestration.sdk_session import SDKSession

    volume = modal.Volume.from_name(runtime_volume_name(), version=2)
    fingerprints = [remote_cache_fingerprint(spec, volume) for spec in specs]
    if fingerprints[0] != fingerprints[1]:
        raise RuntimeError("Profiles must share the same ready cache")
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "reference.png").write_bytes(png)
    atomic_json(args.output / "plan.json", plan)
    staged = stage_input(volume, SDKSession(), args.output, {**ref, "path": "reference.png"})
    if staged != ref:
        raise RuntimeError("Reference identity changed")
    project = "compare-images-" + uuid4().hex[:10]
    reports = []
    for index in selected:
        reports.append(run_profile(args.model, specs[index], fingerprints[index], project, ref, volume, args.output))
    atomic_json(args.output / "summary.json", reports)


if __name__ == "__main__":
    main()
