"""Queue independent media jobs, preserving durable receipts and deployment identity."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import argparse
import json
import math
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

from orchestration.sdk import Backend, model_specs
from orchestration.deployment_state import model_source_version
from runtime.config.storage import volume_key
from runtime.serving.deployment_probe import probe_name
from runtime.tasks.job_client import check_record, remote_record
from runtime.tasks.task_identity import intent_digest
from runtime.tasks.task_spec import prepare, execution_signature, result_prefix
from runtime.utils.files import atomic_json, download_volume_file, read_json
from runtime.utils.outputs import validate_path_component


def require_deployment(backend, spec):
    """Check the exact source/spec/cache identity on a CPU-only versioned endpoint."""
    fingerprint = backend.fingerprint(spec)
    expected = intent_digest([model_source_version(spec), spec, fingerprint])
    actual = backend.modal.Function.from_name(spec["app_name"], probe_name(expected)).remote()
    if actual != expected:
        raise RuntimeError(f"Deployment version mismatch: expected={expected}, actual={actual}")
    return expected


def media_tools(kind):
    if kind == "video" and not all(shutil.which(tool) for tool in ("ffprobe", "ffmpeg")):
        raise RuntimeError("Video verification requires ffprobe and ffmpeg on PATH")


def inspect_media(path, kind):
    if kind == "image":
        from PIL import Image
        with Image.open(path) as image:
            image.load()
            width, height = image.size
        if width <= 0 or height <= 0:
            raise ValueError("Empty image dimensions")
        return {"width": width, "height": height}
    # Inspect the real video stream and decode every frame, not just the MP4 header.
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)],
        capture_output=True, text=True, timeout=30, check=True)
    info = json.loads(probe.stdout)
    video = next((s for s in info["streams"] if s.get("codec_type") == "video"), None)
    if video is None:
        raise ValueError("Missing video stream")
    duration = float(info["format"]["duration"])
    if not math.isfinite(duration) or duration <= 0 or min(video["width"], video["height"]) <= 0:
        raise ValueError("Invalid video dimensions or duration")
    subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-i", str(path),
         "-map", "0:v:0", "-abort_on", "empty_output", "-f", "null", "-"],
        capture_output=True, timeout=180, check=True)
    return {"width": video["width"], "height": video["height"], "duration_seconds": duration,
            "fps": video.get("avg_frame_rate"), "codec": video.get("codec_name")}


def run_batch(backend, spec, items, output, project, *, workers=4, timeout=None,
              deployment_version=None):
    """One submission path for images and videos; never replay ambiguous submissions."""
    output = Path(output)
    validate_path_component(project)
    if spec["kind"] not in {"image", "video"} or not items or len({x["id"].lower() for x in items}) != len(items):
        raise ValueError("Expected independent media items with unique IDs")
    if not 1 <= workers <= 8 or (timeout is not None and (not math.isfinite(timeout) or timeout <= 0)):
        raise ValueError("workers must be 1..8 and timeout must be positive")
    media_tools(spec["kind"])
    fingerprint = backend.fingerprint(spec)
    jobs = []
    for item in items:
        _, signature = prepare(spec, item)
        prefix = result_prefix(spec, project, "001", item.get("operation", spec["operation"]))
        jobs.append({"id": item["id"], "prefix": prefix, "intent_hash": signature,
                     "execution_hash": execution_signature(signature, fingerprint)})
    output.mkdir(parents=True, exist_ok=True)
    report = output / "batch-report.json"
    with (output / ".batch-claim").open("x", encoding="utf-8") as stream:
        stream.write(project)
    state = {"status": "submitting", "deployment_version": deployment_version,
             "cache_fingerprint": fingerprint, "jobs": jobs, "results": [], "errors": []}
    atomic_json(report, state)
    started = time.perf_counter()
    for item, job in zip(items, jobs):
        try:
            if remote_record(backend.volume, job["prefix"], item["id"]) is not None:
                raise RuntimeError("Remote output already exists")
            job["status"] = "submitting"
            atomic_json(report, state)
            guard = {} if deployment_version is None else {"deployment_version": deployment_version}
            job["call_id"] = backend.submit(spec, item, job["prefix"], fingerprint, **guard)
            job["status"] = "queued"
            print("QUEUED", spec["service"], item["id"], job["call_id"], flush=True)
        except Exception as exc:
            job["status"] = "uncertain" if job.get("status") == "submitting" else "rejected"
            state["errors"].append({"id": item["id"], "error": f"{type(exc).__name__}: {exc}"})
        atomic_json(report, state)
    state["submission_seconds"] = time.perf_counter() - started
    state["status"] = "collecting"
    atomic_json(report, state)

    def collect(job):
        handle = backend.modal.FunctionCall.from_id(job["call_id"])
        result = handle.get() if timeout is None else handle.get(timeout=timeout)
        check_record(job, result)
        if result["status"] != "completed":
            raise RuntimeError("Generation did not complete")
        name = result["file"]
        target = output / name
        if target.exists():
            raise FileExistsError(target)
        with tempfile.TemporaryDirectory(prefix=".verify-", dir=output) as tmp:
            staged = Path(tmp) / name
            transfer = download_volume_file(
                backend.volume, volume_key(f"/{job['prefix']}/{name}"), staged,
                expected_sha256=result["sha256"], kind=spec["kind"],
                max_bytes=result["bytes"], refuse_existing=True)
            if staged.stat().st_size != result["bytes"]:
                raise ValueError("Remote result size mismatch")
            media = inspect_media(staged, spec["kind"])
            if target.exists():
                raise FileExistsError(target)
            staged.replace(target)
        return {**result, **media, "call_id": job["call_id"], "prefix": job["prefix"],
                "transfer": transfer}

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(collect, job): job for job in jobs if job.get("call_id")}
        for future in as_completed(futures):
            job = futures[future]
            try:
                result = future.result()
                state["results"].append(result)
                job["status"] = "completed"
                print("VERIFIED", spec["service"], job["id"], result["execution_seconds"], flush=True)
            except Exception as exc:
                job["status"] = "collection_failed"
                state["errors"].append({"id": job["id"], "error": f"{type(exc).__name__}: {exc}"})
            atomic_json(report, state)
    state["results"].sort(key=lambda result: result["id"])
    state["status"] = "completed" if len(state["results"]) == len(items) else "incomplete"
    state["wall_seconds"] = time.perf_counter() - started
    atomic_json(report, state)
    return state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("service")
    parser.add_argument("task", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--project", required=True)
    parser.add_argument("--timeout", type=float, default=14400)
    args = parser.parse_args()
    backend = Backend()
    spec = model_specs()[args.service]
    version = require_deployment(backend, spec)
    result = run_batch(backend, spec, read_json(args.task)["items"], args.output, args.project,
                       timeout=args.timeout, deployment_version=version)
    if result["status"] != "completed":
        raise SystemExit("Batch incomplete; inspect receipts before retrying")


if __name__ == "__main__":
    main()
