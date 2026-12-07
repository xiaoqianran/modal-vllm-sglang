"""Bounded, opt-in page-cache prefetch for Pika on one RTX PRO 6000.

Deployment-side adaptation of SGLang #51774: only read verified local weights.
No CUDA imports, model changes, downloads, or cache writes. Default is off.
"""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
import json
import os
import subprocess
import sys
import time

MIB = 1 << 20
CHUNK = 8 * MIB
MAX_WORKERS = 4
MAX_SECONDS = 20
COMPONENTS = ("transformer", "text_encoder", "video_vae", "audio_vae")


def memory_headroom(limit_bytes, *, cgroup=Path("/sys/fs/cgroup"),
                    meminfo=Path("/proc/meminfo")):
    """Conservative host/cgroup headroom; unknown accounting disables prefetch."""
    try:
        current = int((cgroup / "memory.current").read_text().strip())
        maximum = (cgroup / "memory.max").read_text().strip()
        limit = min(limit_bytes, int(maximum)) if maximum != "max" else limit_bytes
        available = next(int(line.split()[1]) * 1024 for line in
                         meminfo.read_text().splitlines() if line.startswith("MemAvailable:"))
        if min(current, limit, available) < 0:
            return 0
        return max(0, min(limit - current, available))
    except (OSError, ValueError, StopIteration, IndexError):
        return 0


def budget_bytes(request_mib, headroom):
    # Leave at least three quarters of observed headroom for actual loading.
    return max(0, min(request_mib * MIB, headroom // 4))


def checkpoint_files(model_path, cache_root):
    """Select only the FL2VA checkpoint; never read Ref2VA or unrelated variants."""
    root, trusted = Path(model_path).resolve(), Path(cache_root).resolve()
    if not root.is_relative_to(trusted):
        return []
    partitions = [p for p in root.iterdir()
                  if p.is_dir() and (p / "model_index.json").is_file()]
    if partitions:
        matches = [p for p in partitions if p.name.lower() == "fl2va"]
        if len(matches) != 1:
            return []
        root = matches[0]
    if not root.resolve().is_relative_to(trusted):
        return []
    index_path = root / "model_index.json"
    if not index_path.resolve().is_relative_to(trusted):
        return []
    index = json.loads(index_path.read_text(encoding="utf-8"))
    groups = []
    for name in COMPONENTS:
        declaration = index.get(name)
        if not isinstance(declaration, list) or not declaration or declaration[0] is None:
            continue
        directory = root / name
        if not directory.is_dir():
            continue
        indices = sorted(directory.glob("*.safetensors.index.json"))
        if indices:
            names = set()
            for manifest in indices:
                if not manifest.resolve().is_relative_to(trusted):
                    raise ValueError("Checkpoint index escapes model cache")
                mapping = json.loads(manifest.read_text(encoding="utf-8"))["weight_map"]
                names.update(mapping.values())
            candidates = []
            for filename in sorted(names):
                if not isinstance(filename, str) or Path(filename).name != filename or not filename.endswith(".safetensors"):
                    raise ValueError("Unexpected checkpoint shard name")
                candidates.append(directory / filename)
        else:
            candidates = sorted(directory.glob("*.safetensors"))
        files = []
        for candidate in candidates:
            resolved = candidate.resolve()
            if not resolved.is_relative_to(trusted) or not resolved.is_file():
                raise ValueError("Checkpoint shard escapes model cache or is missing")
            size = resolved.stat().st_size
            if size > 0:
                files.append((resolved, size))
        if files:
            groups.append(files)
    # SGLang loads larger components first to reduce peak memory.
    groups.sort(key=lambda files: -sum(size for _, size in files))
    seen = set()
    result = []
    for files in groups:
        for path, size in files:
            if path not in seen:
                seen.add(path)
                result.append((path, size))
    return result


def chunks(files, budget, *, chunk_size=CHUNK):
    """Cap total logical reads, including a partial last shard."""
    result = []
    for path, size in files:
        take = min(size, budget)
        for offset in range(0, take, chunk_size):
            result.append((path, offset, min(chunk_size, take - offset)))
        budget -= take
        if budget <= 0:
            break
    return result


def prefetch(model_path, cache_root, request_mib, memory_mib, *,
             headroom=None, now=time.monotonic):
    """Read bounded ranges into the OS cache; stop on pressure or deadline."""
    limit = memory_mib * MIB
    available = headroom or (lambda: memory_headroom(limit))
    before = available()
    budget = budget_bytes(request_mib, before)
    if budget < 64 * MIB:
        return {"status": "skipped", "reason": "memory_headroom", "planned_bytes": 0, "read_bytes": 0}
    jobs = chunks(checkpoint_files(model_path, cache_root), budget)
    planned = sum(length for _, _, length in jobs)
    started = now()
    # Guard against competing initialization consuming the reserved headroom.
    reserve = max(2 * MIB * 1024, before // 2)

    def read_share(share):
        count = 0
        # Keep one read buffer per worker and reuse opened file handles.
        # A short read is not counted as a full chunk.
        buffer = memoryview(bytearray(CHUNK))
        with ExitStack() as stack:
            streams = {}
            for path, offset, length in share:
                if now() - started >= MAX_SECONDS or available() < reserve:
                    break
                try:
                    if path not in streams:
                        streams[path] = stack.enter_context(path.open("rb", buffering=0))
                    stream = streams[path]
                    stream.seek(offset)
                    done = 0
                    while done < length:
                        got = stream.readinto(buffer[done:length])
                        if not got:
                            break
                        done += got
                    count += done
                except OSError:
                    continue
        return count

    workers = min(MAX_WORKERS, len(jobs))
    if workers:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            count = sum(pool.map(read_share, (jobs[i::workers] for i in range(workers))))
    else:
        count = 0
    return {"status": "completed" if planned and count == planned else
            ("partial" if planned else "skipped"), "planned_bytes": planned,
            "read_bytes": count, "seconds": round(now() - started, 3)}


def start_prefetch(spec, paths, gpu_name):
    request = spec.get("pika_prefetch_mib", 0)
    if not request or spec.get("gpu") != "RTX-PRO-6000" or not gpu_name or \
            "RTX PRO 6000" not in gpu_name.upper() or sys.platform != "linux":
        return None
    try:
        from runtime.config.model_cache import cache_directory
        return subprocess.Popen([sys.executable, "-S", str(Path(__file__).resolve()),
                                 str(paths["model"]), cache_directory(spec),
                                 str(request), str(spec.get("memory", 24576))])
    except OSError as exc:
        print(json.dumps({"event": "pika_prefetch_unavailable", "error": str(exc)}), flush=True)
        return None


def finish_prefetch(process):
    if process is None:
        return
    try:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=0.5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=1)
    except (OSError, subprocess.TimeoutExpired):
        pass


if __name__ == "__main__":
    try:
        result = prefetch(sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        result = {"status": "skipped", "reason": type(exc).__name__}
    print(json.dumps({"event": "pika_weight_prefetch", **result}), flush=True)

