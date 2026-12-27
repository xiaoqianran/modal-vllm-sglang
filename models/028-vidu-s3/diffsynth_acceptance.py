"""Explicit CPU environment/preflight or one GPU DiffSynth Avatar acceptance."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from diffsynth_runner import environment_remote, preflight_remote, render_remote, SOURCE, EXPECTED
from runtime.config.storage import volume_key
from runtime.serving.modal_setup import runtime_image, model_volume, model_mounts
from runtime.utils.files import atomic_json, download_volume_file, read_json
from runtime.utils.outputs import validate_path_component

HERE = Path(__file__).resolve().parent
PACKAGES = [
    "torch==2.14.0+cu130", "torchvision==0.29.0+cu130", "torchaudio==2.11.0+cu130",
    "triton==3.8.0", "transformers==5.22.2", "accelerate==1.13.0", "peft==0.22.0",
    "safetensors==0.8.0", "numpy==2.3.5", "av==19.0.2", "einops==0.8.2",
    "modelscope==1.40.3", "entropack==0.1.10", "ftfy==6.3.1", "pandas==3.1.2",
    "imageio==2.39.0", "imageio-ffmpeg==0.8.2",
    "diffsynth @ git+https://github.com/modelscope/DiffSynth-Studio.git@" + SOURCE,
]


def text_encoder_patch_command():
    # Pin the upstream file and change only its explicit T5Gemma backend.
    # No global Transformers or DiffSynth attention configuration changes.
    script = (
        "import importlib.metadata as m,json;"
        "d=m.distribution('diffsynth');"
        "assert json.loads(d.read_text('direct_url.json'))['vcs_info']['commit_id']==" + repr(SOURCE) + ";"
        "p=d.locate_file('diffsynth/models/vidu_s3_text_encoder.py');"
        "s=p.read_text();"
        "old='config._attn_implementation = \"sdpa\"';"
        "new='config._attn_implementation = \"eager\"';"
        "assert s.count(old)==1;"
        "p.write_text(s.replace(old,new));"
        "[q.unlink() for q in (p.parent/'__pycache__').glob(p.stem+'.*.pyc')];"
        "print('VIDU_TEXT_ENCODER_PATCH',p,'eager')"
    )
    return "python -c " + shlex.quote(script)


def image_recipe():
    files = [(HERE / name, "/opt/" + remote) for name, remote in (
        ("diffsynth_runner.py", "diffsynth_runner.py"),
        ("diffsynth_prepare.py", "diffsynth_prepare.py"),
        ("benchmark.py", "benchmark.py"),
        ("model.avatar.candidate.json", "model.candidate.json"),
        ("model.candidate.json", "model.editing.candidate.json"))]
    return runtime_image("debian_slim", python_version="3.12", files=files,
                         apt_packages=["ffmpeg", "git", "build-essential"],
                         uv_packages=PACKAGES, uv_torch_backend="cu130",
                         commands=[text_encoder_patch_command()],
                         uv_only_binary=["torch", "torchvision", "torchaudio", "triton",
                                         "av", "safetensors", "entropack"],
                         env={"DIFFSYNTH_ATTENTION_IMPLEMENTATION": "torch",
                              "DIFFSYNTH_PREFETCH_DEPTH": "1",
                              "DIFFSYNTH_SKIP_DOWNLOAD": "true",
                              "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                              "TRITON_CACHE_DIR": "/data/models/028-vidu-s3-diffsynth/triton"})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=["environment", "common", "preflight", "gpu"], required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--profile", required=True)
    parser.add_argument("--workspace", required=True)
    parser.add_argument("--environment", default="main")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--portrait", type=Path)
    parser.add_argument("--speech", type=Path)
    parser.add_argument("--preflight", type=Path)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    validate_path_component(args.run_id)
    if not args.execute:
        raise SystemExit("Explicit --execute required")
    if args.output.exists():
        raise FileExistsError("Refusing to overwrite output")
    if any(os.getenv(k) for k in ("MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET", "MODAL_SERVER_URL")):
        raise SystemExit("Remove ambient Modal token/server overrides")
    os.environ.update(MODAL_PROFILE=args.profile, MODAL_ENVIRONMENT=args.environment)
    manifest = read_json(HERE / "diffsynth-repackage.json")
    portrait = speech = None
    if args.phase != "environment":
        if not args.portrait or not args.speech:
            parser.error("Portrait and driving speech required")
        if not (0 < args.portrait.stat().st_size <= 10*1024*1024 and 0 < args.speech.stat().st_size <= 1024*1024):
            parser.error("Media size limit")
        portrait, speech = args.portrait.read_bytes(), args.speech.read_bytes()
    gpu = args.phase == "gpu"
    if gpu:
        if not args.preflight:
            parser.error("--gpu requires CPU preflight receipt")
        preflight = read_json(args.preflight)
        media = preflight.get("media", {})
        if (preflight.get("status") != "passed" or preflight.get("source") != SOURCE
                or preflight.get("workspace") != args.workspace or preflight.get("environment") != args.environment
                or preflight.get("models") != EXPECTED
                or preflight.get("text_encoder_backend") != "eager"
                or media.get("portrait_sha256") != hashlib.sha256(portrait).hexdigest()
                or media.get("speech_sha256") != hashlib.sha256(speech).hexdigest()):
            raise RuntimeError("CPU model/media preflight not passed")
    import modal
    if modal.Workspace.from_context().hydrate().name != args.workspace:
        raise RuntimeError("Modal workspace mismatch")
    app = modal.App("vidu-diffsynth-" + args.phase + "-" + args.run_id)
    function = {"environment": environment_remote, "common": preflight_remote,
                "preflight": preflight_remote, "gpu": render_remote}[args.phase]
    call_args = (args.run_id, manifest, preflight["fingerprint"], portrait, speech) if gpu else (
        (manifest, portrait, speech, args.phase == "common") if args.phase in {"common", "preflight"} else ())
    fn = app.function(image=image_recipe(), gpu="B200" if gpu else None,
           cpu=8 if gpu else 2, memory=(131072, 196608) if gpu else 16384,
           timeout=1500 if gpu else 240, startup_timeout=300, retries=0,
           max_containers=1, min_containers=0, buffer_containers=0, scaledown_window=2,
           single_use_containers=True, volumes=model_mounts({}), serialized=False)(function)
    with modal.enable_output(), app.run(environment_name=args.environment):
        print("APP_ID", app.app_id, flush=True)
        call = fn.spawn(*call_args)
        print("CALL_ID", call.object_id, flush=True)
        try:
            receipt = call.get(timeout=1800 if gpu else 300)
        except BaseException:
            call.cancel(terminate_containers=True)
            raise
        receipt.update(app_id=app.app_id, call_id=call.object_id, workspace=args.workspace,
                       environment=args.environment)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if gpu:
        volume = model_volume()
        for name, sha, kind in (("video.mp4", receipt["video_sha256"], "video"),
                ("portrait.png", receipt["media"]["portrait_sha256"], None),
                ("speech.wav", receipt["media"]["speech_sha256"], None)):
            download_volume_file(volume, volume_key(f"/model-results/vidu-s3/{args.run_id}/{name}"),
                                 args.output.parent / name, expected_sha256=sha, kind=kind,
                                 refuse_existing=True, max_bytes=512*1024*1024)
    atomic_json(args.output, receipt)
    print("RESULT", json.dumps(receipt), flush=True)


if __name__ == "__main__":
    main()
