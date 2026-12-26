"""Identify only known launch commands. Never execute a manifest to inspect it."""
from pathlib import PurePosixPath


def engine_name(spec):
    argv = spec.get("command") or []
    if not argv:
        return "python"
    executable = PurePosixPath(argv[0]).name
    if executable in {"basalt", "vllm", "sglang"}:
        return executable
    if len(argv) >= 3 and argv[1] == "-m":
        return argv[2].split(".")[0]
    return "custom"
