"""Bounded, explicit Vidu S3 acceptance CLI. No persistent service."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from benchmark import environment_remote, render_remote
from runtime.config.model_spec import validate
from runtime.config.storage import volume_key
from runtime.serving.image_builder import build_image
from runtime.serving.modal_setup import model_mounts, model_volume
from runtime.utils.files import atomic_json, download_volume_file, read_json
from runtime.utils.outputs import validate_path_component


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=["environment", "gpu"], required=True)
    parser.add_argument("--variant", choices=["editing-pro", "avatar-pro"], default="editing-pro")
    parser.add_argument("--portrait", type=Path)
    parser.add_argument("--speech", type=Path)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--preflight", type=Path)
    parser.add_argument("--profile", required=True)
    parser.add_argument("--workspace", required=True)
    parser.add_argument("--environment", default="main")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    validate_path_component(args.run_id)
    if not args.execute:
        raise SystemExit("Explicit --execute required")
    if any(os.getenv(k) for k in ("MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET", "MODAL_SERVER_URL")):
        raise SystemExit("Remove token/server overrides before selecting an explicit profile")
    os.environ.update(MODAL_PROFILE=args.profile, MODAL_ENVIRONMENT=args.environment)
    if args.output.exists():
        raise FileExistsError("Refusing to overwrite receipt")
    common_file = Path(__file__).with_name("model.candidate.json")
    avatar = args.variant == "avatar-pro"
    config_file = Path(__file__).with_name("model.avatar.candidate.json") if avatar else common_file
    config = validate(read_json(config_file))
    if config["gpu"] != "B200" or config["operation"] != args.variant:
        raise RuntimeError("acceptance must be a single B200 run matching its variant")
    portrait = speech = None
    if avatar:
        if not args.portrait or not args.speech:
            parser.error("Avatar requires --portrait PNG and --speech WAV")
        if not (0 < args.portrait.stat().st_size <= 10*1024*1024 and 0 < args.speech.stat().st_size <= 1024*1024):
            parser.error("Avatar media exceeds size limit")
        portrait, speech = args.portrait.read_bytes(), args.speech.read_bytes()
    elif args.portrait or args.speech:
        parser.error("Editing smoke test uses its original synthetic silent fixture")
    fingerprint = None
    if args.phase == "gpu":
        preflight = read_json(args.preflight)
        if (preflight["status"] != "passed" or preflight["sglang"] != "1.0.1"
                or not preflight.get("perf_logger_check")
                or preflight.get("workspace") != args.workspace
                or preflight.get("environment") != args.environment
                or preflight.get("image_ref") != config["image"]
                or preflight.get("operation") != args.variant):
            raise RuntimeError("CPU preflight not passed")
        if avatar:
            media = preflight.get("media") or {}
            if (media.get("portrait_sha256") != hashlib.sha256(portrait).hexdigest()
                    or media.get("speech_sha256") != hashlib.sha256(speech).hexdigest()):
                raise RuntimeError("Avatar media differs from CPU preflight")
        fingerprint = preflight["fingerprint"]
        if len(fingerprint) != 64:
            raise RuntimeError("bad cache fingerprint")
    import modal
    if modal.Workspace.from_context().hydrate().name != args.workspace:
        raise SystemExit("Modal workspace mismatch")
    app = modal.App("vidu-" + args.phase + "-" + args.run_id)
    image = (build_image(config, offline=True)
             .add_local_file(str(config_file), "/opt/model.candidate.json", copy=False)
             .add_local_file(str(Path(__file__).with_name("benchmark.py")), "/opt/benchmark.py", copy=False))
    if avatar:
        image = image.add_local_file(str(common_file), "/opt/model.editing.candidate.json", copy=False)
    gpu = args.phase == "gpu"
    fn = app.function(image=image, gpu="B200" if gpu else None,
                      cpu=config["cpu"] if gpu else 2, memory=config["memory"] if gpu else 8192,
                      timeout=1500 if gpu else 240, startup_timeout=300,
                      # Vidu weights exclude the US, EU, UK and Korea. Never fall back globally.
                      region="ap-southeast", max_containers=1, min_containers=0,
                      buffer_containers=0, retries=0, scaledown_window=2, single_use_containers=True,
                      volumes=model_mounts(config), serialized=False)(
                          render_remote if gpu else environment_remote)
    with modal.enable_output(), app.run(environment_name=args.environment):
        print("APP_ID", app.app_id, flush=True)
        call = fn.spawn(args.run_id, fingerprint, portrait, speech) if gpu else fn.spawn(portrait, speech)
        print("CALL_ID", call.object_id, flush=True)
        try:
            receipt = call.get(timeout=1800 if gpu else 300)
        except BaseException:
            call.cancel(terminate_containers=True)
            raise
        receipt.update(app_id=app.app_id, call_id=call.object_id, workspace=args.workspace,
                       environment=args.environment, image_ref=config["image"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if gpu:
        volume = model_volume()
        artifacts = [("video.mp4", receipt["video_sha256"], "video")]
        if avatar:
            artifacts += [("portrait.png", receipt["media"]["portrait_sha256"], None),
                          ("speech.wav", receipt["media"]["speech_sha256"], None)]
        else:
            artifacts += [("input.mp4", receipt["source_sha256"], "video")]
        for name, digest, kind in artifacts:
            download_volume_file(volume, volume_key(f"/model-results/vidu-s3/{args.run_id}/{name}"),
                                 args.output.parent / name, expected_sha256=digest,
                                 kind=kind, refuse_existing=True, max_bytes=512*1024*1024)
    atomic_json(args.output, receipt)
    print("RESULT", json.dumps(receipt), flush=True)


if __name__ == "__main__":
    main()
