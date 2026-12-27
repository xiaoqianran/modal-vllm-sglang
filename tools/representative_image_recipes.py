"""Trusted, versioned experiment recipes and a CPU build-layer dependency audit."""
import inspect
import json
from pathlib import Path
import shlex

MANIFEST = Path(__file__).resolve().parents[1] / "benchmarks/representative_cpu_recipes.json"
AUDIT_MARKER = "BENCH_ENVIRONMENT_AUDIT "
BUILD_KEYS = ("python_version", "uv_packages", "uv_torch_backend", "uv_requirements",
              "uv_only_binary", "uv_extra_index_url", "apt_packages")


def load_recipe(name):
    recipes = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if name not in recipes:
        raise ValueError("Unknown representative CPU build recipe")
    return recipes[name]


def image_for_recipe(recipe):
    from runtime.serving.modal_setup import runtime_image

    return runtime_image(recipe["image"], env={}, attach_runtime_source=False,
                         **{key: recipe[key] for key in BUILD_KEYS if key in recipe})


def audit(expected):
    # This function's source runs only within an image's CPU build layer.
    # Do not load any model, launch an engine, or touch a GPU.
    import hashlib
    import importlib
    import importlib.metadata
    import json
    import platform
    import sys

    actual = {}
    errors = []
    for dist, pinned in expected["packages"].items():
        try:
            actual[dist] = importlib.metadata.version(dist)
        except importlib.metadata.PackageNotFoundError:
            actual[dist] = None
        if not actual[dist] or actual[dist].split("+", 1)[0] != pinned:
            errors.append("package mismatch: " + dist)
    for module in expected["imports"]:
        try:
            importlib.import_module(module)
        except Exception as exc:
            errors.append(module + ": " + type(exc).__name__ + ": " + str(exc)[:300])
    torch = sys.modules.get("torch")
    cuda = getattr(getattr(torch, "version", None), "cuda", None)
    py = ".".join(map(str, sys.version_info[:2]))
    arch = platform.machine()
    if py != expected["python"]:
        errors.append("Python minor mismatch")
    if cuda != expected["cuda"]:
        errors.append("torch compiled CUDA mismatch")
    if arch not in ("x86_64", "AMD64"):
        errors.append("architecture mismatch")
    inventory = sorted((str(d.metadata.get("Name")), d.version) for d in importlib.metadata.distributions())
    report = {"packages": actual, "python": platform.python_version(), "arch": arch,
              "torch_compiled_cuda": cuda, "inventory_count": len(inventory),
              "inventory_sha256": hashlib.sha256(json.dumps(inventory).encode()).hexdigest(),
              "imported_modules": expected["imports"], "errors": errors,
              "scope": "CPU metadata and Python imports; no GPU ABI or model validation"}
    print("BENCH_ENVIRONMENT_AUDIT " + json.dumps(report, sort_keys=True), flush=True)
    if errors:
        raise RuntimeError("Representative capability audit failed")


def audit_command(recipe):
    source = inspect.getsource(audit) + "\naudit(" + repr(recipe["audit"]) + ")"
    # Dockerfile RUN instructions must be a single physical line even when
    # the shell command is quoted. Escape Python source newlines explicitly.
    # Imported CUDA images may expose only python3 or a Conda/venv binary.
    # Prefer the explicitly installed engine interpreter over system Python.
    return ('if [ -x /opt/conda/bin/python ]; then py=/opt/conda/bin/python; '
            'elif [ -x /opt/venv/bin/python ]; then py=/opt/venv/bin/python; '
            'else py="$(command -v python || command -v python3)"; fi; '
            'test -n "$py" && "$py" -c ' + shlex.quote("exec(" + repr(source) + ")"))
