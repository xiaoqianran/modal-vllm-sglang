"""Bounded immutable compiler seeds. Only local private paths are compiler-writable."""
import json
import os
import re
import shutil
import tarfile
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path, PurePosixPath

from runtime.tasks.task_identity import intent_digest
from runtime.utils.files import atomic_json, sha256_file

CACHE_DIRS = {"torchinductor": "TORCHINDUCTOR_CACHE_DIR",
              "triton": "TRITON_CACHE_DIR", "cuda": "CUDA_CACHE_PATH"}
MAX_BYTES = 256 * 1024**2
MAX_FILES = 50_000
MAX_MANIFEST_BYTES = 64 * 1024
SHA = re.compile(r"[0-9a-f]{64}")


def emit(phase, **fields):
    print("RELAY_COMPILER_CACHE " + json.dumps({"phase": phase, **fields}, sort_keys=True), flush=True)


def _manifest(path, identity):
    if path.is_symlink() or path.stat().st_size > MAX_MANIFEST_BYTES or not SHA.fullmatch(path.stem):
        raise ValueError("Invalid compiler manifest size or name")
    value = json.loads(path.read_text(encoding="utf-8"))
    if (not isinstance(value, dict) or value.get("version") != 1 or value.get("identity") != identity
            or value.get("archive_sha256") != path.stem
            or not 0 < value.get("archive_bytes", 0) <= MAX_BYTES
            or not 0 < value.get("payload_bytes", 0) <= MAX_BYTES
            or not 0 < value.get("file_count", 0) <= MAX_FILES):
        raise ValueError("Compiler manifest does not match identity or limits")
    archive = path.with_suffix(".tar")
    if archive.is_symlink() or archive.stat().st_size != value["archive_bytes"] or sha256_file(archive) != path.stem:
        raise ValueError("Compiler archive size or SHA mismatch")
    return archive, value


def restore(entry, identity, root):
    """Validate before exposing any local files. No partial restore survives."""
    started = time.perf_counter()
    error = None
    candidates = sorted(entry.glob("*.json"))[:16]
    for path in candidates:
        try:
            archive, manifest = _manifest(path, identity)
            with tempfile.TemporaryDirectory(dir=root.parent, prefix=".restore-") as tmp:
                stage = Path(tmp)
                seen, size = set(), 0
                with tarfile.open(archive, "r:") as tar:
                    for member in tar:
                        posix = PurePosixPath(member.name)
                        if (not member.isfile() or posix.is_absolute() or len(posix.parts) < 2
                                or ".." in posix.parts or "\\" in member.name
                                or posix.as_posix() != member.name or posix.parts[0] not in CACHE_DIRS
                                or member.name in seen):
                            raise ValueError("Unsafe compiler archive entry")
                        seen.add(member.name)
                        size += member.size
                        if size > MAX_BYTES or len(seen) > MAX_FILES:
                            raise ValueError("Compiler archive expansion limit")
                        dest = stage.joinpath(*posix.parts)
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        with tar.extractfile(member) as source, dest.open("xb") as target:
                            shutil.copyfileobj(source, target, 4*1024**2)
                        if dest.stat().st_size != member.size:
                            raise ValueError("Truncated compiler entry")
                        dest.chmod(0o600 | (member.mode & 0o100))
                if size != manifest["payload_bytes"] or len(seen) != manifest["file_count"]:
                    raise ValueError("Compiler archive manifest coverage mismatch")
                stage.rename(root)
            return {**manifest, "status": "restored", "seconds": time.perf_counter()-started}
        except (OSError, ValueError, TypeError, KeyError, tarfile.TarError) as exc:
            error = type(exc).__name__
    return {"status": "fallback" if error else "miss", "reason": error,
            "seconds": time.perf_counter()-started}


def publish(entry, identity, root):
    """Stage complete immutable archive and marker, in that order.

    The existing native result collecting Volume commit publishes both after
    successful inference/validation. Compiler writes only target the local workspace.
    """
    started = time.perf_counter()
    entry.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=entry, prefix=".publish-") as tmp:
        staged = Path(tmp) / "seed.tar"
        size = count = 0
        with tarfile.open(staged, "w:") as tar:
            for name in CACHE_DIRS:
                for path in sorted((root/name).rglob("*")):
                    if not path.is_file() or path.is_symlink() or path.suffix == ".lock" or "locks" in path.parts:
                        continue
                    if not path.resolve().is_relative_to(root.resolve()):
                        raise ValueError("Compiler cache file escapes private root")
                    count += 1
                    stat = path.stat()
                    size += stat.st_size
                    if size > MAX_BYTES or count > MAX_FILES:
                        raise ValueError("Compiler cache exceeds publication limits")
                    member = tarfile.TarInfo(path.relative_to(root).as_posix())
                    member.size, member.mode = stat.st_size, 0o600 | (stat.st_mode & 0o100)
                    with path.open("rb") as source:
                        tar.addfile(member, source)
        archive_bytes = staged.stat().st_size
        if not count or not size or archive_bytes > MAX_BYTES:
            raise ValueError("Empty or oversized compiler archive")
        digest = sha256_file(staged)
        archive = entry / (digest + ".tar")
        manifest = entry / (digest + ".json")
        record = {"version": 1, "identity": identity, "archive_sha256": digest,
                  "archive_bytes": archive_bytes, "payload_bytes": size, "file_count": count}
        if archive.exists():
            if archive.stat().st_size != archive_bytes or sha256_file(archive) != digest:
                raise ValueError("Existing immutable archive is damaged")
        else:
            os.replace(staged, archive)
        if manifest.exists():
            _, previous = _manifest(manifest, identity)
            if previous != record:
                raise ValueError("Existing compiler manifest differs")
        else:
            atomic_json(manifest, record)
        return {**record, "status": "staged_for_result_commit", "seconds": time.perf_counter()-started}


@contextmanager
def compiler_workspace(identity, *, base=Path("/tmp/relayvsr-compiler-cache"),
                       store=Path("/data/compiler-cache/relayvsr")):
    """One invocation owns its fixed path; the serial runtime prevents overlap.

    identity=None is a private, nonpersistent workspace (eager or failed probe).
    """
    key = intent_digest(identity) if identity is not None else "nonpersistent"
    base.mkdir(parents=True, exist_ok=True)
    root = base / key
    if root.exists():
        # Refuse stale bytes. A nonpersistent private path is still safe.
        emit("restore", key=key, status="fallback", reason="stale_private_workspace")
        identity = None
        root = Path(tempfile.mkdtemp(dir=base, prefix="fallback-"))
    entry = store / key
    state = restore(entry, identity, root) if identity is not None else {"status": "disabled"}
    emit("restore", key=key, **{k:v for k,v in state.items() if k != "identity"})
    root.mkdir(exist_ok=True)
    env = {variable: str(root/name) for name,variable in CACHE_DIRS.items()}
    env.update(TORCHINDUCTOR_FX_GRAPH_CACHE="1")
    try:
        def complete():
            if identity is None or state["status"] == "restored":
                return
            try:
                evidence = publish(entry, identity, root)
                emit("publish", key=key, **{k:v for k,v in evidence.items() if k != "identity"})
            except (OSError, ValueError, TypeError, KeyError, tarfile.TarError) as exc:
                emit("publish", key=key, status="fallback", reason=type(exc).__name__)
        yield env, complete
    finally:
        shutil.rmtree(root, ignore_errors=True)
