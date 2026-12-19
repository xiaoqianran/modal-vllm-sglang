"""CPU-only, resumable HF Bucket migration. Source objects are never deleted."""
from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from datetime import timedelta, timezone
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import modal

app = modal.App("migrate-hf-daily")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("huggingface-hub==2.4.0", "python-dotenv>=1.2.4")
    .add_local_python_source("runtime")
)
SECRET = modal.Secret.from_name("huggingface-secret", required_keys=["HF_TOKEN"])
DEFAULT_BUCKET = "seachen/modal-vllm-sglang-assets"
MEDIA = {".png", ".jpg", ".jpeg", ".webp", ".avif", ".mp4"}


def read_json(bucket, path):
    from runtime.archive.huggingface import public_url
    with urlopen(public_url(bucket, path), timeout=60) as response:
        data = response.read(16 * 1024 * 1024 + 1)
    if len(data) > 16 * 1024 * 1024:
        raise ValueError(f"JSON too large: {path}")
    return json.loads(data)


def day_of(entry):
    # Original public upload timestamp, in the same timezone as new works.
    stamp = entry.uploaded_at or entry.mtime
    if stamp is None or stamp.tzinfo is None:
        raise ValueError(f"Missing historical timestamp: {entry.path}")
    return stamp.astimezone(timezone(timedelta(hours=8))).strftime("%Y%m%d")


def safe_name(value):
    return re.sub(r"[^A-Za-z0-9_-]+", "-", str(value)).strip("-_")[:64] or "unnamed"


def daily(day, folder):
    return f"{day[:4]}/{day[4:]}/{folder}"


def inventory(bucket):
    from huggingface_hub import HfApi
    return {e.path: e for e in HfApi(token=False).list_bucket_tree(bucket, recursive=True)
            if e.type == "file"}


def make_plan(bucket, files):
    from runtime.archive.works import (derivative_path, media_path, parse_media,
                                       task_path, validate_task, work_prefix)

    groups, warnings = [], []
    covered = set()
    native = defaultdict(list)
    for path in sorted(files):
        if path.startswith("works/"):
            native[path.split("/")[1]].append(path)

    for old, paths in sorted(native.items()):
        try:
            source_task = f"works/{old}/task.json"
            definition = validate_task(old, read_json(bucket, source_task))
            day = day_of(files[source_task])
            name, digest = old.rsplit("--", 1)
            identity = f"{day}.{name}--{digest[:16]}"
            validate_task(identity, definition)
            jobs = {(j["item"], j["step"]) for j in definition["jobs"]}
            copies = {}
            slots = set()
            used = {source_task}
            for path in paths:
                parsed = parse_media(path)
                if not parsed:
                    continue
                slot = (parsed["item"], parsed["step"])
                if slot not in jobs or slot in slots:
                    raise ValueError(f"Unrecognized or ambiguous job: {path}")
                slots.add(slot)
                target = media_path({"id": identity, "item": slot[0], "step": slot[1]},
                                    "." + parsed["ext"])
                copies[target] = path
                sibling = derivative_path(path)
                if sibling in files:
                    copies[derivative_path(target)] = sibling
                    used.add(sibling)
                used.add(path)
            if not slots:
                raise ValueError("No published media")
            groups.append({"kind": "work", "prefix": work_prefix(identity),
                           "id": identity, "definition": definition, "copies": copies,
                           "source_task": source_task})
            covered.update(used)
        except (KeyError, ValueError, OSError, TypeError) as exc:
            warnings.append({"work": old, "reason": str(exc)})

    # Old public manifests recover project labels, original filenames and derivatives.
    references = defaultdict(list)
    for path in sorted(files):
        if path.startswith("manifests/") and path.endswith(".json"):
            manifest = read_json(bucket, path)
            if manifest.get("schema") != "studio-gallery-v1" or manifest.get("bucket") != bucket:
                continue
            for row in manifest.get("assets", []):
                if row.get("path") in files:
                    references[row["path"]].append(row)

    loose = {}
    for path, entry in sorted(files.items()):
        if path in covered or not path.startswith(("assets/", "projects/")):
            continue
        suffix = PurePosixPath(path).suffix.lower()
        if suffix not in MEDIA:
            continue
        rows = references.get(path, [])
        projects = {r.get("project") for r in rows if isinstance(r.get("project"), str)}
        project = next(iter(projects)) if len(projects) == 1 else (
            path.split("/")[1] if path.startswith("projects/") else "unassigned")
        # The legacy prefix separates imports from executable work definitions.
        label = "legacy-" + safe_name(project) + "-" + hashlib.sha256(project.encode()).hexdigest()[:8]
        prefix = daily(day_of(entry), label)
        group = loose.setdefault(prefix, {"kind": "legacy", "prefix": prefix,
                                          "project": project, "copies": {}, "assets": []})
        names = sorted({str(r.get("name")) for r in rows if r.get("name")})
        stem = safe_name(PurePosixPath(names[0]).stem) if names else "media"
        tag = hashlib.sha256(path.encode()).hexdigest()[:16]
        target = f"{prefix}/{stem}-{tag}{suffix}"
        group["copies"][target] = path
        record = {"source": path, "path": target, "bytes": entry.size,
                  "xet_hash": entry.xet_hash, "references": rows, "derivatives": []}
        for row in rows:
            for kind in ("preview", "poster", "thumbnail"):
                derivative = row.get(kind)
                if not isinstance(derivative, dict) or derivative.get("path") not in files:
                    continue
                source = derivative["path"]
                ext = PurePosixPath(source).suffix.lower()
                if ext not in MEDIA:
                    continue
                key = hashlib.sha256(source.encode()).hexdigest()[:12]
                dest = f"{prefix}/{stem}-{tag}.{kind}-{key}{ext}"
                group["copies"][dest] = source
                record["derivatives"].append({"source": source, "path": dest})
                covered.add(source)
        group["assets"].append(record)
        covered.add(path)
    groups.extend(loose[k] for k in sorted(loose))
    targets = set()
    prefixes = set()
    for group in groups:
        if group["prefix"] in prefixes:
            raise ValueError(f"Conflicting project destination: {group['prefix']}")
        prefixes.add(group["prefix"])
        for target in group["copies"]:
            if target in targets:
                raise ValueError(f"Conflicting media destination: {target}")
            targets.add(target)
    return groups, sorted(p for p in files if p.split("/")[0] in {
        "works", "assets", "projects", "previews", "thumbnails", "indexes",
        "manifests", "sprint3d"} and p not in covered), warnings


def verify_copy(bucket, source, target, original):
    from huggingface_hub import get_bucket_file_metadata
    meta = get_bucket_file_metadata(bucket, target, token=False)
    if (meta.size != original.size or not meta.xet_file_data
            or meta.xet_file_data.file_hash != original.xet_hash):
        raise ValueError(f"Xet identity or size mismatch: {source} -> {target}")


def apply_group(bucket, group, files, provider):
    from huggingface_hub import batch_bucket_files
    from runtime.archive.works import publish_task

    # Preflight all occupied paths before any mutation. Never intentionally overwrite.
    current = inventory(bucket)
    pending = []
    for target, source in sorted(group["copies"].items()):
        original = files[source]
        if not original.xet_hash:
            raise ValueError(f"Missing Xet identity: {source}")
        if target in current:
            verify_copy(bucket, source, target, original)
        else:
            pending.append(("bucket", bucket, original.xet_hash, target))
    for offset in range(0, len(pending), 32):
        batch_bucket_files(bucket, copy=pending[offset:offset + 32], token=provider.token)
    for target, source in sorted(group["copies"].items()):
        verify_copy(bucket, source, target, files[source])
    with TemporaryDirectory() as tmp:
        workspace = Path(tmp)
        if group["kind"] == "work":
            # Publish metadata last so the gallery discovers complete copied works.
            publish_task(provider, group["id"], group["definition"], workspace)
        else:
            data = (json.dumps({"schema": "legacy-import-v1", "project": group["project"],
                                "assets": group["assets"]}, ensure_ascii=False,
                               sort_keys=True, indent=2) + "\n").encode()
            local = workspace / "metadata.json"
            local.write_bytes(data)
            provider.publish(local, group["prefix"] + "/metadata.json", "sha256",
                             expected_sha256=hashlib.sha256(data).hexdigest())
    return len(pending)


@app.function(image=image, secrets=[SECRET], cpu=2, memory=2048, timeout=7200,
              max_containers=1)
def migrate(bucket: str, apply: bool = False, prefix: str = "") -> dict:
    from runtime.archive.huggingface import HuggingFaceBucket
    files = inventory(bucket)
    groups, retained, warnings = make_plan(bucket, files)
    groups = [g for g in groups if g["prefix"].startswith(prefix)]
    report = {"bucket": bucket, "dry_run": not apply, "groups": [], "retained": retained,
              "warnings": warnings, "deletion_performed": False}
    provider = HuggingFaceBucket(bucket) if apply else None
    for group in groups:
        row = {"prefix": group["prefix"], "kind": group["kind"], "copies": group["copies"],
               "bytes": sum(files[s].size for s in group["copies"].values())}
        if apply:
            try:
                row["new_copies"] = apply_group(bucket, group, files, provider)
                row["status"] = "verified"
            except Exception as exc:
                row["status"] = "failed"
                row["error"] = f"{type(exc).__name__}: {exc}"
        else:
            row["status"] = "planned"
        report["groups"].append(row)
        print(f"{row['status']} {row['prefix']} ({len(row['copies'])} files)", flush=True)
    return report


@app.local_entrypoint()
def main(bucket: str = DEFAULT_BUCKET, apply: bool = False, prefix: str = "",
         report: str = "hf-daily-migration-report.json"):
    """Generate a plan by default; --apply copies without deleting. --prefix limits scope."""
    result = migrate.remote(bucket, apply, prefix)
    path = Path(report)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Report: {path.resolve()}")
    if any(g["status"] == "failed" for g in result["groups"]):
        raise SystemExit("Some groups failed; rerun after resolving reported conflicts.")
