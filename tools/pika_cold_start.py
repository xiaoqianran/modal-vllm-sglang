"""Isolated single-PRO-6000 Pika cold-start A/B benchmark.

Default: write reproducible configurations only, no cloud work.
--execute: check the existing cache, then run ephemeral apps sequentially.
No production redeployment, downloads of weights, retries, or GPU fallback.
"""
import argparse
import copy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
import uuid
from unittest.mock import patch

from runtime.config.model_spec import ROOT, validate
from runtime.tasks.task_identity import intent_digest
from runtime.utils.files import atomic_json, read_json

BASE = ROOT / "models/video-001-pika-h3-flex/model.rtx-pro-6000-cu130.json"
PROMPT = "A small wooden sailboat moves gently across a quiet lake at sunrise, steady camera, natural motion and synchronized lake sounds."


def profiles(base, run_id, *, cpu=4, memory_mib=24576, prefetch_mib=4096):
    if not (1 <= cpu <= 16 and 24576 <= memory_mib <= 196608 and 64 <= prefetch_mib <= 8192):
        raise ValueError("CPU=1..16, memory=24576..196608 MiB, prefetch=64..8192 MiB")
    arms = {}
    for name, budget in (("control", 0), ("prefetch", prefetch_mib)):
        spec = copy.deepcopy(base)
        spec.update(gpu="RTX-PRO-6000", cpu=cpu, memory=memory_mib,
                    memory_snapshot="off", max_containers=1, max_inputs=1,
                    target_inputs=1, pika_prefetch_mib=budget,
                    app_name=f"pika-cold-{run_id}-{name}",
                    endpoint_label=f"pika-cold-{name}")
        if "--model-variant" not in spec["command"]:
            spec["command"].extend(["--model-variant", "fl2va"])
        elif spec["command"][spec["command"].index("--model-variant") + 1] != "fl2va":
            raise ValueError("Only the FL2VA partition is supported")
        arms[name] = validate(spec)
    return arms


def item_for(round_number, short_edge):
    return {"id": f"generate-{round_number:02d}", "operation": "t2va",
            "prompt": PROMPT, "seed": 1234,
            "params": {"seconds": 5, "num_inference_steps": 6,
                       "target": {"short_edge": short_edge, "aspect_ratio": "16:9",
                                  "duration_seconds": 5.0}}}


def decoded_hash(path):
    """Compare decoded frames of both streams, not just MP4 metadata."""
    result = subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-i", str(path),
         "-map", "0:v:0", "-map", "0:a:0", "-f", "framemd5", "-"],
        check=True, capture_output=True, timeout=180)
    return hashlib.sha256(result.stdout).hexdigest()


def check_gpu(info, spec, fingerprint, version):
    if (info.get("spec_hash") != intent_digest(spec)
            or info.get("cache_fingerprint") != fingerprint
            or info.get("deployment_version") != version
            or "RTX PRO 6000" not in (info.get("engine_gpu_name") or "").upper()
            or not info.get("container_id")):
        raise RuntimeError("Cannot verify PRO 6000 deployment identity")


def run_arm(backend, config, output, project, *, rounds, short_edge, timeout):
    from orchestration.deployment_state import model_source_version
    from runtime.config.storage import volume_key
    from runtime.serving.model_runtime import create_app
    from runtime.tasks.job_client import check_record, remote_record
    from runtime.tasks.task_spec import prepare, execution_signature, result_prefix
    from runtime.utils.files import download_volume_file
    from tools.run_image_batch import inspect_media

    spec = validate(read_json(config))
    fingerprint = backend.fingerprint(spec)
    version = intent_digest([model_source_version(spec), spec, fingerprint])
    output.mkdir()
    report_path = output / "report.json"
    report = {"status": "running", "spec_hash": intent_digest(spec), "cache": fingerprint,
              "version": version, "requests": []}
    atomic_json(report_path, report)
    try:
        with patch.dict(os.environ, {"MODEL_DEPLOY_VERSION": version}):
            app, handle = create_app(config)
        with backend.modal.enable_output(), app.run():
            model = handle()
            started = time.perf_counter()
            info = model.deployment_info.spawn().get(timeout=timeout)
            check_gpu(info, spec, fingerprint, version)
            report["ready"] = {**info, "sdk_seconds": time.perf_counter() - started}
            atomic_json(report_path, report)
            for number in range(1, rounds + 1):
                item = item_for(number, short_edge)
                _, signature = prepare(spec, item)
                prefix = result_prefix(spec, project, "001", "t2va")
                job = {"id": item["id"], "prefix": prefix, "intent_hash": signature,
                       "execution_hash": execution_signature(signature, fingerprint)}
                if remote_record(backend.volume, prefix, item["id"]) is not None:
                    raise RuntimeError("Existing result: refusing duplicate GPU submission")
                row = {"id": item["id"], "status": "submitting"}
                report["requests"].append(row)
                atomic_json(report_path, report)
                started = time.perf_counter()
                call = model.generate_one.spawn(item, prefix, fingerprint, intent_digest(spec),
                                                expected_deployment_version=version)
                row["call_id"] = call.object_id
                row["status"] = "submitted"
                atomic_json(report_path, report)
                record = call.get(timeout=timeout)
                row["sdk_seconds"] = time.perf_counter() - started
                check_record(job, record)
                if record["status"] != "completed":
                    raise RuntimeError("Generation incomplete")
                target = output / record["file"]
                download_volume_file(backend.volume, volume_key("/" + prefix + "/" + record["file"]),
                                     target, expected_sha256=record["sha256"], kind="video",
                                     max_bytes=record["bytes"], refuse_existing=True)
                if target.stat().st_size != record["bytes"]:
                    raise RuntimeError("Video size mismatch")
                media = inspect_media(target, "video")
                expected = (1344, 768) if short_edge == 768 else (864, 480)
                if (media["width"], media["height"]) != expected:
                    raise RuntimeError("Unexpected output dimensions")
                boundary = model.deployment_info.spawn().get(timeout=timeout)
                check_gpu(boundary, spec, fingerprint, version)
                if boundary["container_id"] != info["container_id"]:
                    raise RuntimeError("Container changed; warm latency comparison invalid")
                row.update(status="completed", record=record, media=media,
                           decoded_sha256=decoded_hash(target), resources=boundary["resources"],
                           container_id_at_probe=boundary["container_id"])
                atomic_json(report_path, report)
        report["status"] = "passed"
    except Exception as exc:
        report.update(status="incomplete", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        atomic_json(report_path, report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--model-spec", type=Path, default=BASE,
                        help="Explicit Pika engine profile; default preserves the known baseline")
    parser.add_argument("--single-arm", choices=("control", "prefetch"),
                        help="Run only one arm to validate an engine version without duplicate cloud work")
    parser.add_argument("--cpu", type=int, default=4)
    parser.add_argument("--memory-mib", type=int, default=24576)
    parser.add_argument("--prefetch-mib", type=int, default=4096)
    parser.add_argument("--short-edge", type=int, choices=(480, 768), default=768)
    parser.add_argument("--rounds", type=int, choices=(2, 3), default=2)
    parser.add_argument("--order", choices=("control-first", "prefetch-first"), default="control-first")
    parser.add_argument("--timeout", type=int, default=900)
    args = parser.parse_args()
    if not 30 <= args.timeout <= 3600:
        parser.error("timeout=30..3600 seconds")
    run_id = datetime.now(timezone.utc).strftime("%y%m%d%H%M%S") + "-" + uuid.uuid4().hex[:6]
    arms = profiles(read_json(args.model_spec), run_id, cpu=args.cpu, memory_mib=args.memory_mib,
                    prefetch_mib=args.prefetch_mib)
    if args.single_arm:
        arms = {args.single_arm: arms[args.single_arm]}
    root = ROOT / ".runtime/pika-cold-start" / run_id
    root.mkdir(parents=True)
    configs = {}
    for name, spec in arms.items():
        configs[name] = root / (name + ".json")
        atomic_json(configs[name], spec)
    report = {"status": "planned", "gpu": "RTX-PRO-6000",
              "short_edge": args.short_edge, "rounds": args.rounds,
              "request": item_for(1, args.short_edge), "order": args.order, "model_spec": str(args.model_spec),
              "single_arm": args.single_arm, "arms": {}}
    atomic_json(root / "summary.json", report)
    print("REPORT", root, flush=True)
    if not args.execute:
        return
    from orchestration.sdk import Backend
    from tools.run_image_batch import media_tools
    try:
        media_tools("video")
        backend = Backend()
        # A missing cache is a hard preflight block, before starting either app.
        fingerprints = {name: backend.fingerprint(spec) for name, spec in arms.items()}
        if len(set(fingerprints.values())) != 1:
            raise RuntimeError("A/B cache mismatch")
        report["cache_fingerprint"] = next(iter(fingerprints.values()))
        order = ("control", "prefetch") if args.order == "control-first" else ("prefetch", "control")
        for name in order:
            if name not in arms:
                continue
            config = configs[name]
            report["arms"][name] = run_arm(
                backend, config, root / name, f"pika-cold-{run_id}-{name}",
                rounds=args.rounds, short_edge=args.short_edge, timeout=args.timeout)
            atomic_json(root / "summary.json", report)
        if args.single_arm:
            requests = report["arms"][args.single_arm]["requests"]
            report["decoded_frame_match"] = [r["decoded_sha256"] == requests[0]["decoded_sha256"]
                                             for r in requests]
            report["status"] = "passed" if all(report["decoded_frame_match"]) else "nonidentical_output"
        else:
            control, prefetch = (report["arms"][name]["requests"] for name in ("control", "prefetch"))
            report["decoded_frame_match"] = [a["decoded_sha256"] == b["decoded_sha256"]
                                             for a, b in zip(control, prefetch)]
            # No claim about first DiT forward or warm page-cache state without engine traces.
            report["status"] = "passed" if all(report["decoded_frame_match"]) else "nonidentical_output"
    except Exception as exc:
        report.update(status="incomplete", error=f"{type(exc).__name__}: {exc}")
    atomic_json(root / "summary.json", report)
    print(json.dumps({"status": report["status"], "error": report.get("error")}), flush=True)
    if report["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
