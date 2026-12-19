"""Finalize a successful HF daily migration after independent verification.

Only objects enumerated in the verified migration report are candidates.
Incomplete native works, infrastructure indexes, and unrelated assets survive.
"""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.error import HTTPError

from huggingface_hub import batch_bucket_files

from urllib.request import urlopen
from huggingface_hub import HfApi
from runtime.archive.huggingface import public_url


def inventory(bucket):
    return {e.path: e for e in HfApi(token=False).list_bucket_tree(bucket, recursive=True)
            if e.type == "file"}


def read_json(bucket, path):
    with urlopen(public_url(bucket, path), timeout=60) as response:
        return json.load(response)
from runtime.archive.aliases import ALIAS_PATH
from runtime.archive.huggingface import HuggingFaceBucket
from runtime.archive.works import parse_media, validate_task


def active_work_ids():
    # A locally unfinished scene may still publish to its frozen legacy path.
    active = set()
    for plan_file in Path(".runtime/tasks").rglob("plan.json"):
        identity = None
        try:
            plan = json.loads(plan_file.read_text(encoding="utf-8-sig"))
            identity = (plan.get("work") or {}).get("id")
            if not identity:
                continue
            state = json.loads(plan_file.with_name("state.json").read_text(encoding="utf-8-sig"))
            jobs = state.get("jobs", {})
            if not jobs or any(j.get("status") != "completed" for j in jobs.values()):
                active.add(identity)
        except (OSError, ValueError, TypeError):
            if identity:
                active.add(identity)
    return sorted(active)


def finalize(report, apply=False, active_ids=None):
    if report["dry_run"] or any(g["status"] != "verified" for g in report["groups"]):
        raise ValueError("A fully verified migration report is required")
    bucket = report["bucket"]
    active = set(active_ids if active_ids is not None else active_work_ids())
    files = inventory(bucket)
    paths, works, protected = {}, {}, []
    candidates = set()
    for group in report["groups"]:
        copies = group["copies"]
        prefix = group["prefix"]
        if group["kind"] == "work":
            source = next(s for s in copies.values() if s.startswith("works/"))
            old = source.split("/")[1]
            year, date, folder = prefix.split("/")
            new = f"{year}{date}.{folder}"
            old_task = f"works/{old}/task.json"
            new_task = f"{prefix}/metadata.json"
            definition = validate_task(new, read_json(bucket, new_task))
            physical = {p for p in files if p.startswith("works/" + old + "/")}
            mapped = set(copies.values()) | {old_task}
            published = {f"{p['step']}/{p['item']}" for path in copies if (p := parse_media(path))}
            if old in active or physical - mapped or published != {j["key"] for j in definition["jobs"]}:
                protected.append({"work": old, "reason": "incomplete or changed work"})
                continue
            if old_task in files and validate_task(old, read_json(bucket, old_task)) != definition:
                raise ValueError(f"Task definition changed: {old}")
            paths[old_task] = new_task
            works[old] = new
            if old_task in files:
                candidates.add(old_task)
        else:
            metadata = read_json(bucket, prefix + "/metadata.json")
            if metadata.get("schema") != "legacy-import-v1":
                raise ValueError(f"Legacy metadata missing or changed: {prefix}")
        for target, source in sorted(copies.items()):
            if not target.startswith(prefix + "/") or source.startswith(prefix + "/"):
                raise ValueError("Unsafe migration path")
            if source.split("/")[0] not in {"works", "assets", "projects", "previews", "thumbnails"}:
                raise ValueError(f"Unsupported delete source: {source}")
            dest = files[target]
            if source in files:
                src = files[source]
                if not src.xet_hash or (src.size, src.xet_hash) != (dest.size, dest.xet_hash):
                    raise ValueError(f"Copy differs: {source} -> {target}")
                candidates.add(source)
            paths.setdefault(source, target)

    # Preserve protected works even if referenced elsewhere.
    for p in protected:
        prefix = "works/" + p["work"] + "/"
        candidates = {s for s in candidates if not s.startswith(prefix)}
    previous = {"paths": {}, "works": {}}
    if ALIAS_PATH in files:
        previous = read_json(bucket, ALIAS_PATH)
        if previous.get("schema") != "hf-daily-aliases-v1" or previous.get("bucket") != bucket:
            raise ValueError("Unknown alias manifest")
    for old, target in previous.get("paths", {}).items():
        if old in paths and paths[old] != target:
            raise ValueError(f"Conflicting historical alias: {old}")
        paths[old] = target
    works = {**previous.get("works", {}), **works}
    value = {"schema": "hf-daily-aliases-v1", "bucket": bucket, "paths": paths, "works": works}
    result = {"bucket": bucket, "dry_run": not apply, "protected": protected,
              "candidates": len(candidates), "candidate_bytes": sum(files[p].size for p in candidates),
              "deleted": [], "aliases": len(paths)}
    if not apply:
        return result
    provider = HuggingFaceBucket(bucket)
    body = (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode()
    # Publish and verify compatibility map before removing any source.
    with TemporaryDirectory() as tmp:
        local = Path(tmp) / ALIAS_PATH
        local.write_bytes(body)
        if value != previous:
            batch_bucket_files(bucket, add=[(local, ALIAS_PATH)], token=provider.token)
        provider.verify_digest(ALIAS_PATH, len(body), hashlib.sha256(body).hexdigest())
    # Re-list immediately before deletion and validate that neither source nor
    # destination changed after the first independent inventory.
    fresh = inventory(bucket)
    for source in candidates:
        for p in (source, paths[source]):
            if (fresh[p].size, fresh[p].xet_hash) != (files[p].size, files[p].xet_hash):
                raise ValueError(f"Object changed before cleanup: {p}")
    ordered = sorted(candidates)
    for offset in range(0, len(ordered), 32):
        batch_bucket_files(bucket, delete=ordered[offset:offset + 32], token=provider.token)
    remaining = inventory(bucket)
    for source in ordered:
        dest = paths[source]
        if source in remaining or dest not in remaining:
            raise RuntimeError(f"Deletion verification failed: {source}")
        if (remaining[dest].size, remaining[dest].xet_hash) != (files[dest].size, files[dest].xet_hash):
            raise RuntimeError(f"Destination changed during cleanup: {dest}")
    result["deleted"] = ordered
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--output", type=Path, default=Path(".runtime/hf-daily-cleanup-report.json"))
    args = parser.parse_args()
    result = finalize(json.loads(args.report.read_text(encoding="utf-8-sig")), args.apply)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({**result, "deleted": len(result["deleted"])}, ensure_ascii=False))


if __name__ == "__main__":
    main()



# The same finalizer can run from the CPU cloud environment, avoiding slow
# local HF access. Local task identities are passed explicitly.
import modal
app = modal.App("finalize-hf-daily")
image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("huggingface-hub==2.4.0", "python-dotenv>=1.2.4")
         .add_local_python_source("runtime"))


@app.function(image=image, secrets=[modal.Secret.from_name("huggingface-secret",
              required_keys=["HF_TOKEN"])], cpu=1, memory=1024, timeout=1800, max_containers=1)
def finalize_remote(report, apply, active_ids):
    return finalize(report, apply, active_ids)


@app.local_entrypoint()
def cloud_main(report: str = ".runtime/hf-daily-migration-report.json",
               apply: bool = False, output: str = ".runtime/hf-daily-cleanup-report.json"):
    data = json.loads(Path(report).read_text(encoding="utf-8-sig"))
    value = finalize_remote.remote(data, apply, active_work_ids())
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({**value, "deleted": len(value["deleted"])}, ensure_ascii=False))
