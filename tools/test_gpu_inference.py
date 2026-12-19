"""Small end-to-end GPU acceptance runner for deployed media models.

Run via: uv run python -m tools.test_gpu_inference
Each service uses its current model.json and exact deployment identity.
No deployment, downloads of weights, automatic retries or archive dispatch.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
import math
import re
import time
import uuid

from orchestration.sdk import Backend, model_specs
from runtime.config.model_spec import ROOT, operations
from runtime.config.storage import runtime_volume_name
from runtime.tasks.task_identity import intent_digest
from runtime.utils.files import atomic_json
from tools.run_image_batch import media_tools, require_deployment, run_batch


SERVICES = ("moss", "minimax-omni", "minimax", "pika", "ming-design")
IMAGE_PROMPT = "A red ceramic teapot on a pale wooden table beside a small white vase, soft window light, realistic photograph."
EDIT_PROMPT = "Change the red teapot to cobalt blue. Preserve the table, vase, lighting and camera composition."
VIDEO_PROMPT = "A small wooden sailboat moves gently across a quiet lake at sunrise, steady camera, natural motion."


def lock_versions(spec):
    """Report the lock's expected versions, not a fabricated installed-package probe."""
    lock = ROOT / "runtime/serving/locks" / spec["uv_requirements"]
    names = {"torch", "torchvision", "torchaudio", "torchcodec", "triton", "flashinfer-python",
             "vllm", "vllm-omni", "sglang", "sglang-kernel", "sgl-deep-gemm", "sgl-deep-ep",
             "nvidia-cuda-runtime"}
    rows = {}
    for raw in lock.read_text(encoding="utf-8").splitlines():
        line = raw.rstrip(" \\")
        for sep in ("==", " @ "):
            if sep in line and line.split(sep, 1)[0] in names:
                name, value = line.split(sep, 1)
                rows[name] = value
                break
    return rows


def smoke_item(spec, number, original=None):
    if original is not None:
        return {"id": "edit-01", "operation": "i2i", "prompt": EDIT_PROMPT, "seed": 1234,
                "image_artifact": {"path": original["prefix"] + "/" + original["file"],
                                   "sha256": original["sha256"], "size": original["bytes"]}}
    return {"id": f"generate-{number:02d}", "operation": spec["operation"],
            "prompt": VIDEO_PROMPT if spec["kind"] == "video" else IMAGE_PROMPT,
            "seed": 1234}


def deployment_evidence(backend, spec, version, timeout):
    """Inspect a live GPU after generation; do not label probe timing as inference timing."""
    model = backend.modal.Cls.from_name(spec["app_name"], spec.get("modal_class", "Model"))()
    before = time.perf_counter()
    info = model.deployment_info.spawn().get(timeout=timeout)
    if (info.get("deployment_version") != version or info.get("spec_hash") != intent_digest(spec)
            or info.get("cache_fingerprint") != backend.fingerprint(spec)
            or info.get("volume") != runtime_volume_name()
            or info.get("cloud_artifacts") != 1
            or "generate_one" not in info.get("methods", [])):
        raise RuntimeError("Live deployment contract mismatch")
    return {**info, "probe_seconds": time.perf_counter() - before}


def run_service(spec, root, project, *, rounds, timeout, require_restore, require_cuda):
    service = spec["service"]
    output = root / service
    output.mkdir()
    report_path = output / "report.json"
    report = {"service": service, "status": "running", "backend": spec.get("uv_torch_backend"),
              "required_backend": require_cuda, "stages": [], "diagnostics": []}
    started = time.perf_counter()
    atomic_json(report_path, report)
    try:
        if require_cuda is not None and report["backend"] != require_cuda:
            raise RuntimeError(f"Config is {report['backend']}, expected {require_cuda}")
        report["expected_packages"] = lock_versions(spec)
        report["package_evidence"] = "expected versions from the exact deployment lock; not live package introspection"
        media_tools(spec["kind"])
        backend = Backend()
        version = require_deployment(backend, spec)
        report["deployment_version"] = version
        atomic_json(report_path, report)
        original = None
        # Each model's requests are sequential; different models run in parallel.
        # First and subsequent request latency are measured without asserting that
        # Modal used the same container or that the first request was a cold boot.
        for number in range(1, rounds + 1):
            item = smoke_item(spec, number)
            batch = run_batch(backend, spec, [item], output / item["id"], project,
                              workers=1, timeout=timeout, deployment_version=version)
            report["stages"].append({"name": item["id"], **batch})
            atomic_json(report_path, report)
            if batch["status"] != "completed":
                raise RuntimeError(f"{item['id']} incomplete; inspect batch receipts")
            if original is None:
                original = batch["results"][0]
        if "i2i" in operations(spec):
            item = smoke_item(spec, 1, original)
            batch = run_batch(backend, spec, [item], output / item["id"], project,
                              workers=1, timeout=timeout, deployment_version=version)
            report["stages"].append({"name": item["id"], **batch})
            atomic_json(report_path, report)
            if batch["status"] != "completed":
                raise RuntimeError("Image edit incomplete; inspect batch receipts")
            # Byte equality detects an unchanged output, but is not semantic scoring.
            if batch["results"][0]["sha256"] == original["sha256"]:
                raise RuntimeError("Image edit returned the unchanged original bytes")
        info = deployment_evidence(backend, spec, version, timeout)
        report["diagnostics"].append(info)
        snapshot = info.get("snapshot_evidence") or {}
        report["snapshot_probe_restored"] = bool(snapshot.get("restored_from_capture"))
        report["snapshot_configured"] = spec.get("memory_snapshot", "off") == "gpu"
        if require_restore and report["snapshot_configured"] and not report["snapshot_probe_restored"]:
            raise RuntimeError("No positive GPU snapshot restore evidence")
        report["status"] = "passed"
    except Exception as exc:
        report["status"] = "incomplete"
        report["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        report["wall_seconds"] = time.perf_counter() - started
        atomic_json(report_path, report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("services", nargs="*", help="Services: " + ", ".join(SERVICES) + " (default: all)")
    parser.add_argument("--output", type=Path, default=ROOT / ".runtime/gpu-smoke")
    parser.add_argument("--rounds", type=int, default=2, help="Sequential generation requests per model")
    parser.add_argument("--workers", type=int, default=2, help="Concurrent model services, max 4")
    parser.add_argument("--timeout", type=float, default=14400, help="Maximum wait per Modal call")
    parser.add_argument("--require-cuda", metavar="cuNNN", help="Require this configured CUDA backend before submitting any GPU work")
    parser.add_argument("--require-restore", action="store_true", help="Require positive restore evidence for snapshot-enabled services")
    args = parser.parse_args()
    services = list(dict.fromkeys(args.services or SERVICES))
    if not 1 <= args.workers <= 4 or not 1 <= args.rounds <= 5 or not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("workers=1..4, rounds=1..5 and positive timeout required")
    unknown = set(services) - set(SERVICES)
    if unknown:
        parser.error(f"Unknown GPU acceptance services: {sorted(unknown)}")
    if args.require_cuda is not None and not re.fullmatch(r"cu\d{3}", args.require_cuda):
        parser.error("--require-cuda must be cuNNN, e.g. cu130")
    specs = model_specs()
    missing = set(services) - specs.keys()
    if missing:
        parser.error(f"Missing model configurations: {sorted(missing)}")
    project = "gpu-smoke-" + datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:8]
    root = args.output / project
    root.mkdir(parents=True, exist_ok=False)
    summary = {"project": project, "status": "running", "services": {s: {"status": "pending"} for s in services}}
    atomic_json(root / "summary.json", summary)
    print("REPORT", root, flush=True)
    with ThreadPoolExecutor(max_workers=min(args.workers, len(services))) as pool:
        futures = {pool.submit(run_service, specs[s], root, project, rounds=args.rounds,
                               timeout=args.timeout, require_restore=args.require_restore,
                               require_cuda=args.require_cuda): s for s in services}
        for future in as_completed(futures):
            service = futures[future]
            try:
                summary["services"][service] = future.result()
            except Exception as exc:
                summary["services"][service] = {"status": "incomplete", "error": f"{type(exc).__name__}: {exc}"}
            atomic_json(root / "summary.json", summary)
    summary["status"] = "passed" if all(row["status"] == "passed" for row in summary["services"].values()) else "incomplete"
    atomic_json(root / "summary.json", summary)
    if summary["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
