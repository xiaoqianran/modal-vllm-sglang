"""CPU-only, SHA-pinned ModelScope repackage preparation for Vidu 028."""
import argparse
import hashlib
import json
import os
import re
from pathlib import Path, PurePosixPath
import time

REPO = "DiffSynth-Studio/Vidu-S3-Repackage"
REVISION = "96d736a9bb41066bd5309e9217284fc3212f610b"
MANIFEST = Path(__file__).with_name("diffsynth-repackage.json")
CACHE = "/data/models/028-vidu-s3-diffsynth/" + REVISION


def validate_manifest(manifest):
    if manifest.get("repo") != REPO or manifest.get("revision") != REVISION:
        raise ValueError("Wrong repackage identity")
    files = manifest.get("files", [])
    if len(files) != 11 or {f["path"] for f in files} != {
            f"avatar-pro/quantized/model-{i:05d}-of-00011.safetensors" for i in range(1, 12)}:
        raise ValueError("Expected eleven unique W4A8 shards")
    for f in files:
        path = PurePosixPath(f["path"])
        if (path.parent.as_posix() != "avatar-pro/quantized" or
                not path.name.startswith("model-") or path.suffix != ".safetensors" or
                not 0 < f["size"] <= 10_000_000_000 or len(f["sha256"]) != 64):
            raise ValueError("Invalid repackage shard")
    return files


def file_sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def download_shard(item):
    import modal
    started = time.monotonic()
    target = Path(CACHE) / item["path"]
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        size, digest = target.stat().st_size, file_sha(target)
        if size != item["size"] or digest != item["sha256"]:
            raise RuntimeError("Existing immutable shard failed verification")
        return {**item, "status": "reused", "seconds": time.monotonic() - started}
    volume = modal.Volume.from_name("model-store", create_if_missing=False)
    # Persist SDK-native range files under the pinned revision. Only the SDK
    # appends ranges and verifies Content-Range and final SHA; no manual stitching.
    # This namespace is single-writer per shard across the whole experiment.
    staging = Path(CACHE) / ".sdk-staging"
    try:
        from modelscope_hub import HubApi
        local = Path(HubApi(endpoint=os.getenv("MODEL_REPACKAGE_ENDPOINT") or None,
                           download_total_timeout=int(os.getenv("MODEL_REPACKAGE_BUDGET", "700"))).download_file(
                REPO, "model", item["path"], revision=REVISION,
                local_dir=staging, cache_dir=staging / ".hub" / target.name,
                expected_sha256=item["sha256"], file_size=item["size"]))
        if local.resolve() != (staging / item["path"]).resolve():
            raise RuntimeError("SDK returned an unexpected local path")
        if local.stat().st_size != item["size"] or file_sha(local) != item["sha256"]:
            raise RuntimeError("ModelScope shard SHA256 mismatch")
        if target.exists():
            raise RuntimeError("Concurrent immutable shard publication; refuse overwrite")
        local.rename(target)
        volume.commit()
        result = {**item, "status": "downloaded", "seconds": time.monotonic() - started}
        print("SHARD_VERIFIED", json.dumps(result), flush=True)
        return result
    except Exception as exc:
        # The SDK joins its range threads before raising. Commit the now-stable
        # SDK part files, which can be resumed by the same pinned SDK and split
        # layout from a later *sequential* run. They are never published as weights.
        preserved = False
        try:
            volume.commit()
            preserved = True
        except Exception:
            pass
        result = {**item, "status": "failed", "error_type": type(exc).__name__,
                  "error": re.sub(r"https?://\S+", "[url]", str(exc))[:500],
                  "staging_committed": preserved, "seconds": time.monotonic() - started}
        print("SHARD_FAILED", json.dumps(result), flush=True)
        return result


def publish_manifest(manifest, receipts):
    import modal
    files = validate_manifest(manifest)
    if len(receipts) != len(files):
        raise RuntimeError("Incomplete shard receipts")
    by_path = {r["path"]: r for r in receipts}
    for item in files:
        receipt = by_path[item["path"]]
        target = Path(CACHE) / item["path"]
        if (receipt["sha256"] != item["sha256"] or receipt["size"] != item["size"]
                or target.stat().st_size != item["size"]):
            raise RuntimeError("Shard publication mismatch")
    marker = Path(CACHE) / "ready.json"
    if marker.exists() and json.loads(marker.read_text()) != manifest:
        raise RuntimeError("Existing repackage marker mismatch")
    if not marker.exists():
        temporary = marker.with_name("ready." + os.urandom(8).hex() + ".tmp")
        temporary.write_text(json.dumps(manifest, sort_keys=True), encoding="utf-8")
        temporary.rename(marker)
    modal.Volume.from_name("model-store", create_if_missing=False).commit()
    return {"status": "verified", "bytes": sum(i["size"] for i in files),
            "files": len(files), "cache": CACHE, "receipts": receipts}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True)
    parser.add_argument("--workspace", required=True)
    parser.add_argument("--environment", default="main")
    parser.add_argument("--run-id", default="repackage")
    parser.add_argument("--region", choices=["ap-southeast", "jp", "us-east", "us-west"])
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=3)
    parser.add_argument("--download-budget", type=int, default=700)
    parser.add_argument("--min-rate", type=int, default=131072)
    parser.add_argument("--endpoint", choices=["https://www.modelscope.cn", "https://www.modelscope.ai"])
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if not 60 <= args.download_budget <= 3600 or not 16384 <= args.min_rate <= 131072:
        parser.error("Download budget must be 60..3600s and minimum rate 16..128KiB/s")
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    files = validate_manifest(manifest)
    if not args.execute:
        print(json.dumps(manifest))
        return
    if any(os.getenv(k) for k in ("MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET", "MODAL_SERVER_URL")):
        raise SystemExit("Remove ambient Modal token/server overrides")
    os.environ.update(MODAL_PROFILE=args.profile, MODAL_ENVIRONMENT=args.environment)
    import modal
    if modal.Workspace.from_context().hydrate().name != args.workspace:
        raise RuntimeError("Modal workspace mismatch")
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,48}", args.run_id):
        parser.error("Invalid run id")
    app = modal.App("vidu-diffsynth-" + args.run_id)
    volume = modal.Volume.from_name("model-store", create_if_missing=False, version=2)
    mounts = {"/data": volume.with_mount_options(sub_path="/inference")}
    image = (modal.Image.debian_slim(python_version="3.12")
             .uv_pip_install("modelscope-hub==0.7.3")
             .env({"PYTHONPATH": "/opt",
                   "MODELSCOPE_DOWNLOAD_PARALLEL_WORKERS": "8",
                   "MODELSCOPE_DOWNLOAD_PART_SIZE_MB": "160",
                   "MODELSCOPE_DOWNLOAD_MAX_RETRIES": "2",
                   "MODELSCOPE_DOWNLOAD_MIN_BYTES_PER_SECOND": str(args.min_rate),
                   "MODEL_REPACKAGE_BUDGET": str(args.download_budget),
                   "MODEL_REPACKAGE_ENDPOINT": args.endpoint or ""})
             .add_local_file(__file__, "/opt/diffsynth_prepare.py"))
    download = app.function(image=image, cpu=1, memory=2048, timeout=args.download_budget + 300, retries=0,
                            max_containers=args.workers, min_containers=0, volumes=mounts,
                            region=args.region)(download_shard)
    publish = app.function(image=image, cpu=1, memory=2048, timeout=120, retries=0,
                           max_containers=1, min_containers=0, volumes=mounts,
                           region=args.region)(publish_manifest)
    with modal.enable_output(), app.run(environment_name=args.environment):
        print("APP_ID", app.app_id, flush=True)
        started = time.monotonic()
        # Existing immutable shards are SHA-checked, never downloaded again.
        # Schedule missing shards first; the lookup determines order only.
        try:
            existing = {PurePosixPath(e.path).name: e.size for e in volume.listdir(
                "/inference" + CACHE.removeprefix("/data") + "/avatar-pro/quantized")}
        except (OSError, FileNotFoundError):
            existing = {}
        files = sorted(files, key=lambda f: existing.get(PurePosixPath(f["path"]).name) == f["size"])
        receipts = list(download.map(files, order_outputs=False))
        failures = [r for r in receipts if r["status"] == "failed"]
        if not failures:
            result = publish.remote(manifest, receipts)
        else:
            result = {"status": "incomplete", "receipts": receipts, "failures": failures}
        result["wall_s"] = time.monotonic() - started
        print("RESULT", json.dumps(result), flush=True)
    if failures:
        raise SystemExit("Incomplete repackage; persistent SDK staging retained")


if __name__ == "__main__":
    # Use an importable module for Modal workers rather than __main__.
    import diffsynth_prepare
    diffsynth_prepare.main()
