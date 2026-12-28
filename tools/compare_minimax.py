"""Run with python -m tools.compare_minimax. Offline unless --execute."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from uuid import uuid4

from runtime.config.model_spec import ROOT, validate
from runtime.config.storage import runtime_volume_name
from runtime.tasks.job_client import remote_cache_fingerprint
from runtime.tasks.task_identity import intent_digest
from runtime.tasks.task_spec import prepare, result_prefix


def paired_specs():
    specs = []
    for folder in ("image-002-minimax-h3-image-sglang", "image-002-minimax-h3-image-vllm"):
        spec = json.loads((ROOT / "models" / folder / "model.json").read_text("utf8"))
        spec.update(max_inputs=2, target_inputs=1, max_containers=1, buffer_containers=0,
                    scaledown_window=15, timeout=600, startup_timeout=900,
                    app_name="compare-" + spec["service"])
        specs.append(validate(spec))
    for key in ("model", "revision", "cache", "gpu", "memory", "cpu", "memory_snapshot",
                "snapshot_warmup", "defaults", "cache_directory"):
        if specs[0][key] != specs[1][key]:
            raise ValueError(f"Unmatched {key}")
    return specs


def sample(i, phase):
    return dict(id=f"{phase}-{i}", seed=731001 + i,
                prompt="A quiet alpine lake at sunrise, pine trees, fine mist, landscape photograph.",
                params={"size": "2048x1152", "num_inference_steps": 6})


def measure(call, phase, width, count=4):
    items = [sample(i, phase) for i in range(count)]
    def timed(item):
        start = perf_counter()
        result = call(item)
        if result.get("status") != "completed":
            raise RuntimeError(f"Missing completion for {item['id']}")
        return perf_counter() - start

    start = perf_counter()
    with ThreadPoolExecutor(max_workers=width) as pool:
        seconds = list(pool.map(timed, items))
    wall = perf_counter() - start
    return dict(phase=phase, concurrency=width, seconds=seconds, wall_s=wall,
                images_per_minute=60 * count / wall)


def run(spec, fingerprint, project):
    from runtime.serving.model_runtime import create_app
    prefix = result_prefix(spec, project, "001", "t2i")
    with TemporaryDirectory() as directory:
        path = Path(directory) / "model.json"
        path.write_text(json.dumps(spec), encoding="utf8")
        app, cls = create_app(path)
        start = perf_counter()
        with app.run():
            model = cls()
            info = model.deployment_info.remote()
            if info["cache_fingerprint"] != fingerprint or info["spec_hash"] != intent_digest(spec):
                raise RuntimeError("Runtime identity changed")
            print(json.dumps(dict(prefix=prefix, ready_s=perf_counter()-start,
                                  container=info["container_id"])), flush=True)

            def call(item):
                return model.generate_one.remote(item, prefix, fingerprint, info["spec_hash"])

            for phase, width, count in (("warmup", 1, 1), ("serial", 1, 4), ("paired", 2, 4)):
                row = measure(call, phase, width, count)
                if model.deployment_info.remote()["container_id"] != info["container_id"]:
                    raise RuntimeError("Container changed during measurement")
                print(json.dumps(dict(service=spec["service"], **row)), flush=True)
    return prefix


def verify_images(volume, prefix):
    from hashlib import sha256
    from io import BytesIO
    from PIL import Image
    from runtime.config.storage import volume_key

    def digest(name):
        path = volume_key(f"/{prefix}/{name}.png")
        with Image.open(BytesIO(b"".join(volume.read_file(path)))) as image:
            if image.size != (2048, 1152):
                raise ValueError(f"Unexpected size: {path}")
            rgb = image.convert("RGB")
            if not any(lo < hi for lo, hi in rgb.getextrema()):
                raise ValueError(f"Uniform image: {path}")
            return sha256(rgb.tobytes()).digest()

    names = ["warmup-0"] + [f"{phase}-{i}" for phase in ("serial", "paired") for i in range(4)]
    with ThreadPoolExecutor(max_workers=4) as pool:
        hashes = dict(zip(names, pool.map(digest, names)))
    matched = sum(hashes[f"serial-{i}"] == hashes[f"paired-{i}"] for i in range(4))
    return dict(prefix=prefix, decoded=len(hashes), matching_pairs=matched)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true", help="Paid ephemeral GPU runs")
    args = parser.parse_args()
    specs = paired_specs()
    for i in range(4):
        left, right = (prepare(spec, sample(i, "serial"))[0] for spec in specs)
        if left != right:
            raise ValueError("Unequal inference payloads")
    print(json.dumps(dict(services=[s["service"] for s in specs], gpu=specs[0]["gpu"],
                          requests_per_service=9, example=left, execute=args.execute)), flush=True)
    if args.execute:
        import modal
        volume = modal.Volume.from_name(runtime_volume_name())
        fingerprints = [remote_cache_fingerprint(spec, volume) for spec in specs]
        if fingerprints[0] != fingerprints[1]:
            raise RuntimeError("Expected a shared cache")
        project = "compare-" + uuid4().hex[:12]
        for spec, fingerprint in zip(specs, fingerprints):
            prefix = run(spec, fingerprint, project)
            print(json.dumps(verify_images(volume, prefix)), flush=True)


if __name__ == "__main__":
    main()
