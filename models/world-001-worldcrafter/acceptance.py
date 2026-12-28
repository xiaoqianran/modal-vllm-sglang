"""One-shot, academic-only Native WorldCrafter CPU preflight or GPU generation."""
import argparse
import json
import os
import shlex
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))
from worldcrafter_runner import GPU_CHOICES, MAX_IMAGE_BYTES, SOURCE, RUNTIME_PATCH, preflight_remote, render_remote, validate_request
from runtime.config.model_spec import validate
from runtime.config.storage import volume_key
from runtime.utils.files import atomic_json, download_volume_file, read_json
from runtime.utils.outputs import validate_path_component


def offline_adapter_patch():
    # Diffusers 0.37 requires an explicit filename even for local paths when
    # HF_HUB_OFFLINE=1. Patch exactly the two calls of the pinned upstream.
    replacements = {
        'WorldCrafterPipeline.lora_state_dict(str(adapter_path))':
            'WorldCrafterPipeline.lora_state_dict(str(adapter_path), weight_name="pytorch_lora_weights.safetensors", local_files_only=True)',
        'pipe.load_lora_weights(str(adapter_path), adapter_name=name)':
            'pipe.load_lora_weights(str(adapter_path), adapter_name=name, weight_name="pytorch_lora_weights.safetensors", local_files_only=True)',
    }
    return (
        'from pathlib import Path\n'
        'p=Path("/opt/worldcrafter/worldcrafter/inference.py")\n'
        's=p.read_text(encoding="utf-8")\n'
        f'for old,new in {replacements!r}.items():\n'
        '    assert s.count(old)==1, old\n'
        '    s=s.replace(old,new)\n'
        'p.write_text(s,encoding="utf-8")\n'
    )


def image_commands():
    return [
        "git init /opt/worldcrafter && cd /opt/worldcrafter && "
        "git remote add origin https://github.com/TencentARC/WorldCrafter.git && "
        f"git fetch --depth 1 --filter=blob:none origin {SOURCE} && "
        "git sparse-checkout init --no-cone && "
        "git sparse-checkout set /README.md /LICENSE.txt /pyproject.toml /inference.py "
        "/worldcrafter/ /uvenv/pyproject.toml /uvenv/uv.lock && "
        "git checkout --detach FETCH_HEAD && "
        f"test $(git rev-parse HEAD) = {SOURCE}",
        "cd /opt/worldcrafter && UV_PYTHON_DOWNLOADS=never uv sync --project uvenv --frozen --no-dev",
        "python -c " + shlex.quote("exec(" + repr(offline_adapter_patch()) + ")"),
    ]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--phase", choices=("preflight", "gpu"), default="preflight")
    p.add_argument("--variant", choices=("base", "fast"), default="fast")
    p.add_argument("--mode", choices=("i2v", "t2v"), default="t2v")
    p.add_argument("--gpu", choices=GPU_CHOICES, default=GPU_CHOICES[0])
    p.add_argument("--prompt", required=True)
    p.add_argument("--negative-prompt", default="blur, distortions, flicker, low quality")
    p.add_argument("--actions", default="forward1x2")
    p.add_argument("--chunks", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--image", type=Path)
    p.add_argument("--run-id", required=True)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--preflight", type=Path)
    p.add_argument("--profile", required=True)
    p.add_argument("--workspace", required=True)
    p.add_argument("--environment", default="main")
    p.add_argument("--execute", action="store_true")
    p.add_argument("--academic-research", action="store_true")
    args = p.parse_args(argv)
    validate_path_component(args.run_id)
    image_bytes = None
    if args.image:
        if not 0 < args.image.stat().st_size <= MAX_IMAGE_BYTES:
            p.error("Input image exceeds 10 MiB limit")
        image_bytes = args.image.read_bytes()
    request = {k: getattr(args, k) for k in ("variant","mode","gpu","prompt","negative_prompt","actions","chunks","seed")}
    identity = validate_request(request, image_bytes)
    if not args.execute:
        print("PLAN", json.dumps({"source": SOURCE, "request_digest": identity, "phase": args.phase,
                                 "gpu": args.gpu, "variant": args.variant, "execute": False}))
        return
    if not args.academic_research:
        p.error("Upstream use is academic-only, pass --academic-research")
    if args.output.exists():
        raise FileExistsError("Refusing to overwrite receipt")
    if any(os.getenv(k) for k in ("MODAL_TOKEN_ID","MODAL_TOKEN_SECRET","MODAL_SERVER_URL")):
        p.error("Remove token/server overrides before selecting an explicit profile")
    os.environ.update(MODAL_PROFILE=args.profile, MODAL_ENVIRONMENT=args.environment)
    gpu = args.phase == "gpu"
    fingerprint = None
    if gpu:
        if not args.preflight:
            p.error("GPU generation requires --preflight receipt")
        receipt = read_json(args.preflight)
        for k, v in {"status":"passed","source":SOURCE,"runtime_patch":RUNTIME_PATCH,"request_digest":identity,
                     "workspace":args.workspace,"environment":args.environment,
                     "volume":os.getenv("MODEL_VOLUME_NAME","model-store")}.items():
            if receipt.get(k) != v:
                raise RuntimeError("Preflight does not match " + k)
        fingerprint = receipt["fingerprint"]
        if not isinstance(fingerprint, str) or len(fingerprint) != 64:
            raise RuntimeError("Invalid preflight fingerprint")
        for name in ("video.mp4","video.json","camera.npy"):
            target = args.output.parent / (args.run_id + "-" + name)
            if target.exists() or target.resolve() == args.output.resolve():
                raise FileExistsError("Refusing to overwrite artifact")
    import modal
    from runtime.serving.modal_setup import model_mounts, model_volume, runtime_image

    if modal.Workspace.from_context().hydrate().name != args.workspace:
        raise SystemExit("Modal workspace mismatch")
    parts = ("shared", args.variant)
    specs = [HERE / f"model.{part}.candidate.json" for part in parts]
    config = validate(read_json(specs[-1]))
    image = runtime_image("debian_slim", python_version="3.11", uv_packages=["uv"],
                          apt_packages=["git","ffmpeg","build-essential"], commands=image_commands(),
                          env={"HF_HUB_OFFLINE":"1","TRANSFORMERS_OFFLINE":"1","PYTHONUNBUFFERED":"1"},
                          files=[(path, "/opt/" + path.name) for path in specs] +
                                [(HERE/"worldcrafter_runner.py","/opt/worldcrafter_runner.py")])
    app = modal.App("worldcrafter-" + args.phase + "-" + args.run_id)
    fn = app.function(image=image, gpu=args.gpu if gpu else None, cpu=8 if gpu else 2,
                      memory=131072 if gpu else 8192, timeout=1800 if gpu else 240,
                      startup_timeout=300, min_containers=0, max_containers=1, buffer_containers=0,
                      retries=0, scaledown_window=2, single_use_containers=True,
                      volumes=model_mounts(config), serialized=False)(render_remote if gpu else preflight_remote)

    with modal.enable_output(), app.run(environment_name=args.environment):
        print("APP_ID", app.app_id, flush=True)
        call = fn.spawn(args.run_id, request, image_bytes, fingerprint) if gpu else fn.spawn(request, image_bytes)
        print("CALL_ID", call.object_id, flush=True)
        try:
            receipt = call.get(timeout=2100 if gpu else 300)
        except BaseException:
            call.cancel(terminate_containers=True)
            raise
        receipt.update(app_id=app.app_id, call_id=call.object_id, workspace=args.workspace,
                       environment=args.environment, volume=os.getenv("MODEL_VOLUME_NAME","model-store"))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if gpu:
        for name, checksum in receipt["artifacts"].items():
            download_volume_file(model_volume(), volume_key(f"/model-results/worldcrafter/{args.run_id}/{name}"),
                                 args.output.parent / (args.run_id + "-" + name),
                                 expected_sha256=checksum, kind="video" if name.endswith(".mp4") else None,
                                 refuse_existing=True, max_bytes=512*1024*1024)
    atomic_json(args.output, receipt)
    print("RESULT", json.dumps(receipt), flush=True)


if __name__ == "__main__":
    main()
