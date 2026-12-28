"""Scaffold a standard Modal image/video service without editing shared code."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from runtime.utils.outputs import validate_path_component
from runtime.config.model_directories import family_number, require_current_directory


def scaffold(directory, service, engine, kind, model, revision, image="debian_slim",
             *, python_version=None, uv_packages=None, uv_torch_backend=None,
             uv_extra_index_url=None, uv_only_binary=False):
    validate_path_component(directory)
    number = require_current_directory(directory)
    validate_path_component(service)
    if engine not in {"vllm", "sglang"} or kind not in {"image", "video"}:
        raise ValueError("Expected vllm/sglang and image/video")
    if number.rpartition("-")[0] != kind:
        raise ValueError(f"Directory category must be {kind}")
    target = ROOT / 'models' / directory
    if target.exists():
        raise FileExistsError(target)
    from runtime.engines.profiles import engine_name
    used = set()
    for folder in (ROOT / "models").glob("*"):
        if not folder.is_dir() or folder.name == "__pycache__":
            continue
        other_number = family_number(folder.name)
        if other_number.rpartition("-")[0] == kind:
            used.add(other_number)
        manifest = folder / "model.json"
        if not manifest.is_file():
            if number == other_number:
                raise ValueError(f"Number {number} belongs to a standalone model family")
            continue
        existing = json.loads(manifest.read_text(encoding="utf-8"))
        same_model = (existing.get("model"), existing.get("kind")) == (model, kind)
        if same_model and number != other_number:
            raise ValueError(f"Use existing model family number {other_number}")
        if number == other_number and not same_model:
            raise ValueError(f"Number {number} belongs to another model family")
        if same_model and existing.get("deployment_profile", engine_name(existing)) == engine:
            raise ValueError(f"Model family already contains profile {engine}")
    next_number = f"{kind}-{max((int(n.rpartition('-')[2]) for n in used), default=0) + 1:03}"
    if number not in used and number != next_number:
        raise ValueError(f"Use next model family number {next_number}")
    command = (["vllm", "serve", "{model_path}", "--served-model-name", "{model}", "--omni", "--enforce-eager"] if engine == "vllm"
               else ["sglang", "serve", "--model-path", "{model_path}"])
    command += ["--host", "0.0.0.0", "--port", "{port}"]
    template = Path(__file__).resolve().parent.parent / "templates/standard-model/model.json"
    spec = json.loads(template.read_text(encoding="utf-8"))
    spec.update(service=service, operation="t2i" if kind == "image" else "t2v",
                kind=kind, model=model, revision=revision, image=image, command=command,
                defaults={"response_format": "b64_json"} if kind == "image" else {})
    if image == "debian_slim" or python_version is not None:
        spec["python_version"] = python_version or "3.12"
    if uv_packages is not None:
        spec["uv_packages"] = list(uv_packages)
    if uv_torch_backend is not None:
        spec["uv_torch_backend"] = uv_torch_backend
    if uv_extra_index_url is not None:
        spec["uv_extra_index_url"] = uv_extra_index_url
    if uv_only_binary:
        spec["uv_only_binary"] = True
    from runtime.config.model_spec import validate, discover
    validate(spec)
    if any(existing["service"] == service for existing in discover(ROOT).values()):
        raise ValueError(f"Service already exists: {service}")
    workflow_id = service + "-" + spec["operation"]
    workflow_path = ROOT / "workflows" / (workflow_id + ".json")
    if workflow_path.exists():
        raise FileExistsError(workflow_path)
    target.mkdir(parents=True)
    (target / "model.json").write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
    bootstrap = 'from pathlib import Path\nimport sys\nsys.path.insert(0, str(Path(__file__).resolve().parents[2]))\n'
    for filename, code in {
        "app.py": 'from runtime.serving.model_runtime import create_app\napp, Model = create_app(Path(__file__).with_name("model.json"))\n',
        "download_model.py": 'from tools.download_models import main as download_main\ndef main(argv=None):\n    download_main([str(Path(__file__).with_name("model.json")), *(argv or [])])\nif __name__ == "__main__":\n    main(sys.argv[1:])\n',
    }.items():
        (target / filename).write_text(bootstrap + code, encoding="utf-8")
    task_name = directory.removeprefix(kind + "-")
    task = {"version": 1, "workflow": workflow_id, "name": task_name, "scene": "001-main", "items": [{"id": "001", "seed": 42, "prompt": "A red paper boat on a lake at sunrise"}]}
    task_path = target / (task_name + ".json")
    task_path.write_text(json.dumps(task, indent=2) + "\n", encoding="utf-8")
    workflow_path.parent.mkdir(parents=True, exist_ok=True)
    workflow_path.write_text(json.dumps({"version": 1, "id": workflow_id,
        "steps": [{"id": "generate", "uses": service + "." + spec["operation"],
                   "inputs": {"prompt": {"ref": "input.prompt"}}}],
        "outputs": {kind: {"ref": "generate." + kind}}}, indent=2) + "\n", encoding="utf-8")
    (target / "README.md").write_text(
        f"# {service}\n\nReview model.json defaults and command against this model's engine requirements.\n"
        "Prefer a native Modal image with pinned uv packages; pin registry alternatives by digest. "
        "This generated template has not been GPU validated.\n\n"
        f"From the repository root:\n```powershell\nuv sync\nuv run python run.py plan models/{directory}/{task_path.name}\n"
        f"uv run python models/{directory}/download_model.py --execute\nuv run python -m modal deploy models/{directory}/app.py\n"
        f"# Keep the worker in another terminal\nuv run python run.py worker\nuv run python run.py run models/{directory}/{task_path.name}\n```\n\nSee ../../docs/add-model.md for SDK workflows and recovery boundaries.\n",
        encoding="utf-8")
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("directory", "service", "model", "revision"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--image", default="debian_slim", help="Native Modal base or explicit registry image")
    parser.add_argument("--python-version", help="Native base Python minor version (default: 3.12)")
    parser.add_argument("--uv-package", dest="uv_packages", action="append", help="Pinned package requirement; repeat for multiple packages")
    parser.add_argument("--uv-torch-backend", help="Explicit CUDA backend, e.g. cu130")
    parser.add_argument("--uv-extra-index-url", help="Official HTTPS wheel index")
    parser.add_argument("--uv-only-binary", action="store_true", help="Reject source distributions")
    parser.add_argument("--engine", choices=["vllm", "sglang"], required=True)
    parser.add_argument("--kind", choices=["image", "video"], required=True)
    print(scaffold(**vars(parser.parse_args())))
