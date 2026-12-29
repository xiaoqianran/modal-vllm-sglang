"""Identify only known launch commands. Never execute a manifest to inspect it."""
from pathlib import PurePosixPath


def engine_name(spec):
    argv = spec.get("command") or []
    if not argv:
        return "python"
    if (len(argv) >= 5 and PurePosixPath(argv[0]).name == "env"
            and argv[1] == "MODEL_PATH={model_path}" and argv[2:5] == ["python", "-m", "sash.server"]):
        return "sash"
    executable = PurePosixPath(argv[0]).name
    if argv[:3] == ["python", "-m", "runtime.engines.ming_design_launcher"]:
        return "sglang"
    if executable in {"basalt", "vllm", "sglang"}:
        return executable
    if len(argv) >= 3 and argv[1] == "-m":
        return argv[2].split(".")[0]
    return "custom"
