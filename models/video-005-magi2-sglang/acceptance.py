"""Explicit private CPU/GPU acceptance; no allocation on default plan."""
import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from benchmark import command, environment_remote, render_remote, spec, SGLANG_VERSION, PROMPT, BATCH_CLI_VERSION
from runtime.config.storage import volume_key
from runtime.tasks.task_identity import intent_digest
from runtime.utils.files import atomic_json, download_volume_file, read_json
from runtime.utils.outputs import validate_path_component


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=["environment", "gpu"], default="environment")
    parser.add_argument("--profile")
    parser.add_argument("--workspace")
    parser.add_argument("--environment", default="main")
    parser.add_argument("--run-id", default="smoke")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--preflight", type=Path)
    parser.add_argument("--seconds", type=int, choices=[2, 5], default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--prompt", default=PROMPT)
    parser.add_argument("--cache-s5", action="store_true")
    parser.add_argument("--batch-three", action="store_true", help="Run three fixed 5s full-step videos in one model process")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    validate_path_component(args.run_id)
    if args.batch_three and (args.phase != "gpu" or args.seconds != 5 or args.cache_s5 or args.prompt != PROMPT):
        parser.error("--batch-three requires --phase gpu --seconds 5, no custom prompt or step cache")
    config = spec()
    argv = command(config, "/local/model", "video.mp4", seconds=args.seconds,
                   seed=args.seed, prompt=args.prompt, cache_s5=args.cache_s5)
    batch_names = ["video"]
    if args.batch_three:
        from batch_runner import batch_cli_requests
        requests = batch_cli_requests(config, "/local/model", "/local/output", seed=args.seed)
        batch_names = [req["name"] for req in requests]
        argv = [req["argv"] for req in requests]
    print("PLAN", json.dumps({"phase": args.phase, "gpu": config["gpu"] if args.phase == "gpu" else None,
                             "volume": config["volume_name"], "volume_version": 2,
                             "execute": args.execute, "batch_three": args.batch_three, "argv": argv}), flush=True)
    if not args.execute:
        return
    if not args.profile or not args.workspace or args.output is None:
        parser.error("Execution requires explicit profile, workspace and output")
    if any(os.getenv(k) for k in ("MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET", "MODAL_SERVER_URL")):
        raise SystemExit("Remove credential/server overrides before selecting a profile")
    if args.output.exists() or (args.phase == "gpu" and any(
            (args.output.parent / (name + ".mp4")).exists() for name in batch_names)):
        raise FileExistsError("Refusing to overwrite acceptance outputs")
    os.environ.update(MODAL_PROFILE=args.profile, MODAL_ENVIRONMENT=args.environment)
    gpu = args.phase == "gpu"
    fingerprint = digest = None
    if gpu:
        if args.preflight is None:
            parser.error("GPU acceptance requires successful CPU --preflight receipt")
        preflight = read_json(args.preflight)
        fingerprint, digest = preflight.get("fingerprint"), preflight.get("spec_hash")
        if (preflight.get("status") != "passed" or preflight.get("sglang") != SGLANG_VERSION
                or preflight.get("workspace") != args.workspace or preflight.get("environment") != args.environment
                or digest != intent_digest(config) or not isinstance(fingerprint, str) or len(fingerprint) != 64):
            raise RuntimeError("Missing or incompatible CPU acceptance receipt")
        if args.batch_three and preflight.get("batch_cli") != {
            "status": "passed", "version": BATCH_CLI_VERSION, "requests": 3,
            "pipeline": "Magi2BasePipeline", "server_args_forwarded": True, "sampling_params_validated": True,
        }:
            raise RuntimeError("Three-video GPU run requires fresh pinned CLI parser CPU acceptance")
    import modal
    from runtime.serving.image_builder import build_image
    from runtime.serving.modal_setup import model_mounts, model_volume
    if modal.Workspace.from_context().hydrate().name != args.workspace:
        raise RuntimeError("Modal workspace mismatch")
    app = modal.App(f"magi2-{args.phase}-{args.run_id}")
    here = Path(__file__).resolve().parent
    image = (build_image(config, offline=True)
             .add_local_file(str(here / "model.candidate.json"), "/opt/model.candidate.json", copy=False)
             .add_local_file(str(here / "benchmark.py"), "/opt/benchmark.py", copy=False)
             .add_local_file(str(here / "batch_runner.py"), "/opt/batch_runner.py", copy=False))
    fn = app.function(image=image, gpu=config["gpu"] if gpu else None,
                      cpu=config["cpu"] if gpu else 2, memory=config["memory"] if gpu else 8192,
                      timeout=config["timeout"] if gpu else 360, startup_timeout=config["startup_timeout"],
                      max_containers=1, min_containers=0, buffer_containers=0, retries=0,
                      scaledown_window=2, single_use_containers=True,
                      volumes=model_mounts(config), serialized=False)(
                          render_remote if gpu else environment_remote)
    call_args = (args.run_id, fingerprint, digest, args.seconds, args.seed, args.prompt, args.cache_s5, args.batch_three) if gpu else ()
    with modal.enable_output(), app.run(environment_name=args.environment):
        print("APP_ID", app.app_id, flush=True)
        call = fn.spawn(*call_args)
        print("CALL_ID", call.object_id, flush=True)
        try:
            receipt = call.get(timeout=config["timeout"] + config["startup_timeout"] + 60 if gpu else 900)
        except BaseException:
            call.cancel(terminate_containers=True)
            raise
        receipt.update(app_id=app.app_id, call_id=call.object_id,
                       workspace=args.workspace, environment=args.environment)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if gpu:
        clips = receipt["clips"] if args.batch_three else [dict(receipt, video_file="video.mp4")]
        if [clip["video_file"] for clip in clips] != [name + ".mp4" for name in batch_names]:
            raise RuntimeError("Unexpected video filenames in acceptance receipt")
        for clip in clips:
            name = clip["video_file"]
            download_volume_file(model_volume(), volume_key(f"/model-results/magi2-sglang/{args.run_id}/{name}"),
                                 args.output.parent / name, expected_sha256=clip["video_sha256"],
                                 kind="video", refuse_existing=True, max_bytes=512*1024*1024)
    atomic_json(args.output, receipt)
    print("RESULT", json.dumps(receipt), flush=True)


if __name__ == "__main__":
    main()
