"""One private SGLang local scheduler, three sequential full-quality requests."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time

from benchmark import BATCH_NAMES, BATCH_CLI_VERSION, command, inspect_video, spec

SCENES = (
    (BATCH_NAMES[0], "A cinematic wide shot of an alpine lake in New Zealand at sunrise, "
     "golden mist sliding above turquoise water, a slow gentle camera dolly along the rocky shore. "
     "The water ripples naturally as a breeze passes through grasses. Natural wind and gentle water "
     "lapping, distant wild birds, no dialogue, no music."),
    (BATCH_NAMES[1], "A finely detailed modern hand-drawn Japanese animated film scene, "
     "a quiet seaside train moves along a coastal railway in the late afternoon, viewed from a "
     "stable tracking camera outside. Blue ocean glints behind the train and wildflowers sway; "
     "delicate cel-shaded light and realistic motion. Natural train rolling on tracks, sea breeze, "
     "no dialogue, no music."),
    (BATCH_NAMES[2], "A cinematic close tracking shot through a peaceful cobbled lane in Kyoto "
     "after rain, warm paper lanterns reflected in puddles, subtle raindrops ripple across the water "
     "as a bicycle rolls past. Realistic contemporary animated film lighting and precise motion, "
     "soft rain and bicycle wheel sounds only, no dialogue, no music."),
)


def batch_cli_requests(config, view, output_root, *, seconds=5, seed=42):
    """Fixed three original prompts, independent seeds, no approximate step cache."""
    if seconds != 5:
        raise ValueError("Three-video acceptance requires the approved 5s duration")
    if type(seed) is not int or not 0 <= seed <= 2**31 - 3:
        raise ValueError("Invalid batch seed")
    return [
        {"name": name, "prompt": prompt, "seed": seed + i,
         "argv": command(config, view, Path(output_root) / (name + ".mp4"),
                         seconds=5, seed=seed + i, prompt=prompt, cache_s5=False)}
        for i, (name, prompt) in enumerate(SCENES)
    ]


def parse_cli(argv):
    # Reuse the exact CLI parser at the pinned SGLang nightly (13017fa037),
    # so native model-specific validation, quantization and residency stay intact.
    from sglang.multimodal_gen.runtime.platforms.plugins import apply_plugin_hooks
    apply_plugin_hooks()
    from sglang.multimodal_gen.runtime.entrypoints.cli.generate import (
        add_multimodal_gen_generate_args, _apply_output_file_path_override,
        _resolve_cli_sampling_params_cls, ServerArgs, generate_request_id,
    )
    from sglang.multimodal_gen.runtime.utils.argparse import FlexibleArgumentParser
    # add_resolved_pipeline_config_cli_args reads sys.argv while registering
    # model-specific options. Match the native command just for construction.
    native = argv[2:]
    original_argv = sys.argv
    try:
        sys.argv = ["sglang", "generate", *native]
        parser = add_multimodal_gen_generate_args(FlexibleArgumentParser())
        args, unknown = parser.parse_known_args(native)
    finally:
        sys.argv = original_argv
    return args, unknown, (
        _apply_output_file_path_override, _resolve_cli_sampling_params_cls,
        ServerArgs, generate_request_id,
    )


def assert_server_args(server_kwargs, view):
    expected = {
        "model_path": str(view), "num_gpus": 4, "ulysses_degree": 4, "tp_size": 1,
        "attention_backend": "fa", "use_fsdp_inference": False, "warmup_mode": "off",
        "component_residency": ["all=component-offload", "text_encoder=layerwise-offload", "dit=resident"],
    }
    for key, value in expected.items():
        if server_kwargs.get(key) != value:
            raise RuntimeError(f"Incorrect native server argument {key}: {server_kwargs.get(key)!r}")


def make_sampling_kwargs(args, req, sampling_cls, override_output, request_id, tmp):
    params = sampling_cls.get_cli_args(args)
    override_output(args, params)
    params["request_id"] = request_id()
    if isinstance(params.get("prompt"), list) and len(params["prompt"]) == 1:
        # DiffGenerator normalizes single-item CLI prompt lists before creating
        # the model-specific SamplingParams.
        params["prompt"] = params["prompt"][0]
    expected = {
        "prompt": req["prompt"], "seed": req["seed"], "num_frames": 126, "fps": 25,
        "width": 1280, "height": 720, "guidance_scale": 1, "num_inference_steps": 16,
        "quality": "high", "save_output": True, "enable_cache_dit": False,
        "output_path": str(tmp), "output_file_name": req["name"] + ".mp4",
    }
    for key, value in expected.items():
        if params.get(key) != value:
            raise RuntimeError(f"Incorrect native sampling argument {key}: {params.get(key)!r}")
    return params


def validate_cli_plan(config, view, tmp, seed):
    """Exercise the pinned wheel parser and argument construction without workers or CUDA."""
    from sglang.multimodal_gen.configs.sample.magi2 import Magi2BaseSamplingParams
    from sglang.multimodal_gen.registry import get_non_diffusers_pipeline_name
    from unittest.mock import patch
    requests = batch_cli_requests(config, view, tmp, seed=seed)
    if get_non_diffusers_pipeline_name(str(view)) != "Magi2BasePipeline":
        raise RuntimeError("Pinned engine does not recognize the local MAGI-2 Base checkpoint")
    for req in requests:
        args, unknown, helpers = parse_cli(req["argv"])
        override_output, _, ServerArgs, request_id = helpers
        # from_cli_args normally constructs a device-dependent ServerArgs.
        # Intercept ONLY that constructor, after real parsing, dynamic option
        # handling and explicit-argument filtering by the installed wheel.
        with patch.object(ServerArgs, "from_dict", side_effect=lambda kwargs: kwargs):
            forwarded = ServerArgs.from_cli_args(args, unknown, argv=req["argv"][2:])
        assert_server_args(forwarded, view)
        params = make_sampling_kwargs(args, req, Magi2BaseSamplingParams, override_output,
                                      request_id, tmp)
        Magi2BaseSamplingParams(**params)
    return {"status": "passed", "version": BATCH_CLI_VERSION, "requests": 3,
            "pipeline": "Magi2BasePipeline", "server_args_forwarded": True,
            "sampling_params_validated": True}


def run_batch(config, view, tmp, target, seed, *, parser=parse_cli, open_generator=None):
    """Use one generator for all clips; publish a durable receipt for each usable clip."""
    from runtime.utils.files import atomic_json
    native_generator = open_generator is None
    if native_generator:
        from sglang.multimodal_gen import DiffGenerator
        open_generator = lambda args: DiffGenerator.from_pretrained(server_args=args, local_mode=True)
    requests = batch_cli_requests(config, view, tmp, seed=seed)
    parsed = [parser(req["argv"]) for req in requests]
    first_args, unknown, helpers = parsed[0]
    override_output, resolve_sampling, ServerArgs, request_id = helpers
    native = requests[0]["argv"][2:]
    forwarded = ServerArgs.get_provided_args(first_args, unknown, argv=native)
    assert_server_args(forwarded, view)
    server_args = ServerArgs.from_cli_args(first_args, unknown, argv=native)
    sampling_cls = resolve_sampling(server_args)
    if native_generator:
        from sglang.multimodal_gen.configs.sample.magi2 import Magi2BaseSamplingParams
        if sampling_cls is not Magi2BaseSamplingParams:
            raise RuntimeError(f"Unexpected sampling class: {sampling_cls.__name__}")
    params_by_request = [make_sampling_kwargs(args, req, sampling_cls, override_output, request_id, tmp)
                         for req, (args, _, _) in zip(requests, parsed)]
    start = time.perf_counter()
    generator = open_generator(server_args)
    load_s = time.perf_counter() - start
    completed = []
    try:
        worker_pids = [p.pid for p in (generator.local_scheduler_process or ())]
        if not worker_pids or any(pid is None for pid in worker_pids):
            raise RuntimeError("Local SGLang worker processes were not created")
        atomic_json(target / "batch-load.json", {
            "load_s": load_s, "driver_pid": os.getpid(), "worker_pids": worker_pids,
        })
        print("BATCH_MODEL_READY", json.dumps({"load_s": load_s, "worker_pids": worker_pids}), flush=True)
        for i, (req, params) in enumerate(zip(requests, params_by_request), 1):
            started = time.perf_counter()
            print("BATCH_CLIP_START", i, req["name"], flush=True)
            generated = generator.generate(sampling_params_kwargs=params)
            elapsed = time.perf_counter() - started
            if generated is None or (isinstance(generated, list) and len(generated) != 1):
                raise RuntimeError(f"Invalid result count for {req['name']}")
            result = generated[0] if isinstance(generated, list) else generated
            live_workers = generator.local_scheduler_process or ()
            if [p.pid for p in live_workers] != worker_pids or not all(p.is_alive() for p in live_workers):
                raise RuntimeError("Original worker processes no longer active")
            path = Path(tmp) / (req["name"] + ".mp4")
            if Path(result.output_file_path).resolve() != path.resolve() or not path.is_file():
                raise RuntimeError(f"Unexpected output path for {req['name']}")
            video = inspect_video(path, 5)
            with path.open("rb") as stream:
                sha = hashlib.file_digest(stream, "sha256").hexdigest()
            dest = target / path.name
            if dest.exists():
                raise FileExistsError(dest)
            shutil.copyfile(path, dest)
            row = {
                "index": i, "name": req["name"], "prompt": req["prompt"], "seed": req["seed"],
                "video_file": path.name, "video": video, "video_bytes": path.stat().st_size,
                "video_sha256": sha, "generation_wall_s": elapsed, "worker_pids": worker_pids,
            }
            metrics = getattr(result, "metrics", None)
            if isinstance(metrics, dict) and isinstance(metrics.get("total_duration_ms"), (float, int)):
                row["engine_total_s"] = metrics["total_duration_ms"] / 1000
            atomic_json(target / (req["name"] + ".json"), row)
            completed.append(row)
            print("BATCH_CLIP_DONE", json.dumps(row, ensure_ascii=False), flush=True)
            del generated, result
        return completed
    finally:
        generator.shutdown()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--view", type=Path, required=True)
    parser.add_argument("--tmp", type=Path, required=True)
    parser.add_argument("--target", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--validate-cli", action="store_true")
    args = parser.parse_args()
    if args.validate_cli:
        print("BATCH_CLI_VALIDATION", json.dumps(validate_cli_plan(spec(args.config), args.view, args.tmp, args.seed)), flush=True)
        return
    if args.target is None:
        parser.error("--target is required for rendering")
    result = run_batch(spec(args.config), args.view, args.tmp, args.target, args.seed)
    print("BATCH_COMPLETE", len(result), flush=True)


if __name__ == "__main__":
    main()
