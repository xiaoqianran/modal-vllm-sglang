"""Private, bounded MAGI-2 482B reference candidate. No public HTTP service."""
from fractions import Fraction
import hashlib
import importlib.metadata as md
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import threading
import time

SGLANG_VERSION = "1.0.2.dev20261231+g13017fa037"
BATCH_CLI_VERSION = "native-argv-v2"
BATCH_NAMES = ("01-alpine-lake", "02-coastal-train", "03-rainy-lanterns")
ROOT = Path(__file__).resolve().parent
PROMPT = ("A quiet rocky coast, waves wash onto the beach. Wide fixed camera, "
          "natural ocean ambience and seabirds, no speech, no music.")


def spec(path=None):
    from runtime.config.model_spec import validate
    from runtime.utils.files import read_json
    return validate(read_json(path or ROOT / "model.candidate.json"))


def command(config, view, output, *, seconds=2, seed=42, prompt=PROMPT, cache_s5=False):
    if type(seconds) is not int or seconds not in (2, 5):
        raise ValueError("Accept only the bounded 2s smoke or 5s benchmark")
    if type(seed) is not int or not 0 <= seed <= 2**31-1:
        raise ValueError("Invalid seed")
    if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 8192:
        raise ValueError("Invalid prompt")
    argv = [value.replace("{model_path}", str(view)) for value in config["command"]]
    argv += ["--seed", str(seed), "--prompt", prompt, "--guidance-scale", "1",
             "--num-inference-steps", "16", "--width", "1280", "--height", "720",
             "--num-frames", "50" if seconds == 2 else "126", "--fps", "25",
             "--save-output", "--output-file-path", str(output),
             "--enable-cache-dit", "true" if cache_s5 else "false"]
    if cache_s5:
        argv += ["--cache-dit-params", json.dumps({"scm_preset": "magi2_s5", "audio_never_skip": True},
                                               separators=(",", ":"))]
    return argv


def model_view(paths, root):
    """Assemble official Base directory layout without duplicating a byte of weights."""
    root.mkdir()
    for component, name, required in (
            ("model", "base", "model.safetensors.index.json"),
            ("text_encoder", "text_encoder", "config.json"),
            ("turbo_vae", "turbo_vae", "model.safetensors"),
            ("vae", "vae", "Wan2.2_VAE.pth"),
            ("ear_vae", "ear_vae", "pretrained_weight/ear_vae_44k.pyt")):
        src = Path(paths[component]).resolve(strict=True)
        if not (src / required).is_file():
            raise RuntimeError(f"missing MAGI-2 view component {name}")
        (root / name).symlink_to(src, target_is_directory=True)
    return root


def validate_topology(devices):
    """Reject any unexpected heterogeneous or undersized allocation before loading."""
    if len(devices) != 4:
        raise RuntimeError("MAGI-2 NVFP4 requires exactly four GPUs (EP4)")
    names = {d["name"] for d in devices}
    caps = {tuple(d["capability"]) for d in devices}
    if len(names) != 1 or len(caps) != 1:
        raise RuntimeError("MAGI-2 requires four homogeneous GPUs")
    name, cap = next(iter(names)), next(iter(caps))
    limits = {(10, 0): ("B200", 160), (10, 3): ("B300", 250)}
    if cap not in limits or limits[cap][0] not in name:
        raise RuntimeError("MAGI-2 requires B200 SM100 or B300 SM103")
    minimum = limits[cap][1]
    if any(d["memory_bytes"] < minimum * 2**30 for d in devices):
        raise RuntimeError("MAGI-2 allocation is below its minimum HBM admission")
    return limits[cap][0]


def topology():
    import torch
    devices = [{"name": torch.cuda.get_device_name(i),
                "capability": list(torch.cuda.get_device_capability(i)),
                "memory_bytes": torch.cuda.get_device_properties(i).total_memory}
               for i in range(torch.cuda.device_count())]
    actual = validate_topology(devices)
    return {"actual_gpu": actual, "devices": devices, "torch_cuda": torch.version.cuda}


def checked_environment():
    from runtime.config.model_cache import verify_cache
    from runtime.tasks.task_identity import intent_digest
    config = spec(Path("/opt/model.candidate.json"))
    version = md.version("sglang")
    if version != SGLANG_VERSION or md.version("torch") != "2.15.0+cu134":
        raise RuntimeError(f"unexpected engine versions: {version}")
    if md.version("flashinfer-python") != "0.7.8":
        raise RuntimeError("unexpected FlashInfer version")
    for tool in ("sglang", "ffmpeg", "ffprobe"):
        if not shutil.which(tool):
            raise RuntimeError(f"missing runtime tool: {tool}")
    return config, verify_cache(config, phase="magi2_cache"), intent_digest(config)


def environment_remote():
    config, verified, digest = checked_environment()
    paths, fingerprint = verified
    with tempfile.TemporaryDirectory() as tmp:
        view = model_view(paths, Path(tmp) / "model")
        help_text = subprocess.run(["sglang", "generate", "--help"], check=True,
                                   capture_output=True, text=True, timeout=120).stdout
        for arg in command(config, view, Path(tmp)/"out.mp4", cache_s5=True):
            if arg.startswith("--") and arg not in help_text:
                raise RuntimeError(f"missing pinned SGLang CLI option {arg}")
        import sys
        subprocess_result = subprocess.run(
            [sys.executable, "/opt/batch_runner.py", "--config", "/opt/model.candidate.json",
             "--view", str(view), "--tmp", tmp, "--validate-cli"],
            capture_output=True, text=True, timeout=120,
        )
        if subprocess_result.returncode != 0:
            raise RuntimeError(f"Pinned batch CLI validation failed: {subprocess_result.stderr[-8000:] or subprocess_result.stdout[-8000:]}")
        prefix = "BATCH_CLI_VALIDATION "
        checks = [json.loads(line[len(prefix):]) for line in subprocess_result.stdout.splitlines()
                  if line.startswith(prefix)]
        if len(checks) != 1 or checks[0].get("version") != BATCH_CLI_VERSION:
            raise RuntimeError("Missing pinned batch CLI parser validation")
    return {"status": "passed", "fingerprint": fingerprint, "spec_hash": digest,
            "sglang": SGLANG_VERSION, "cache_components": sorted(paths), "batch_cli": checks[0]}


def inspect_video(path, seconds):
    info = json.loads(subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)],
        text=True, timeout=30))
    video = [s for s in info["streams"] if s["codec_type"] == "video"]
    audio = [s for s in info["streams"] if s["codec_type"] == "audio"]
    if len(video) != 1 or len(audio) != 1:
        raise RuntimeError("Expected one video and one audio stream")
    v, a = video[0], audio[0]
    if ((v["width"], v["height"]) != (1280, 720) or Fraction(v["avg_frame_rate"]) != 25
            or a["channels"] != 2 or int(a["sample_rate"]) != 44100
            or abs(float(info["format"]["duration"]) - seconds) > .35):
        raise RuntimeError("Unexpected MAGI-2 output media format")
    subprocess.run(["ffmpeg", "-v", "error", "-xerror", "-i", str(path), "-f", "null", "-"],
                   check=True, timeout=60)
    return {"width": v["width"], "height": v["height"], "fps": 25,
            "channels": 2, "sample_rate": 44100, "duration": float(info["format"]["duration"])}


def render_remote(run_id, fingerprint, spec_hash, seconds, seed, prompt, cache_s5, batch_three=False):
    from runtime.serving.modal_setup import model_volume
    from runtime.utils.files import atomic_json
    from runtime.utils.outputs import validate_path_component
    validate_path_component(run_id)
    if batch_three and (seconds != 5 or cache_s5):
        raise ValueError("Batch requires 5s and full 16-step quality")
    began = time.perf_counter()
    gpu = topology()  # before any weight loading, including cache checks
    config, verified, digest = checked_environment()
    paths, actual_fingerprint = verified
    if actual_fingerprint != fingerprint or digest != spec_hash:
        raise RuntimeError("CPU preflight no longer matches this cache or spec")
    target = Path("/data/model-results/magi2-sglang") / run_id
    target.mkdir(parents=True, exist_ok=False)
    volume = model_volume()
    initial = {"status": "started", "run_id": run_id, "gpu": gpu, "spec_hash": digest,
               "fingerprint": fingerprint, "seconds": seconds, "seed": seed, "cache_s5": cache_s5, "batch_three": batch_three,
               "sglang": SGLANG_VERSION, "requested_gpu": config["gpu"],
               "region": os.environ.get("MODAL_REGION"), "container_id": os.environ.get("MODAL_TASK_ID")}
    atomic_json(target / "intent.json", initial)
    volume.commit()
    samples = []
    host_samples = []
    stopped = threading.Event()
    def sample():
        while not stopped.is_set():
            try:
                result = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used",
                    "--format=csv,noheader,nounits"], text=True, timeout=5)
                used = [int(line) for line in result.splitlines()]
                if len(used) == 4:
                    samples.append(used)
            except (OSError, subprocess.SubprocessError, ValueError):
                pass
            try:
                host_samples.append(int(Path("/sys/fs/cgroup/memory.current").read_text().strip()))
            except (OSError, ValueError):
                pass
            stopped.wait(1)
    sampler = threading.Thread(target=sample, daemon=True)
    result = {**initial}
    try:
        with tempfile.TemporaryDirectory() as tmp:
            view = model_view(paths, Path(tmp) / "model")
            output = Path(tmp) / "video.mp4"
            argv = command(config, view, output, seconds=seconds, seed=seed, prompt=prompt, cache_s5=cache_s5)
            env = {**os.environ, "SGLANG_PERF_LOG_DIR": str(Path(tmp) / "perf-logs")}
            sampler.start()
            infer_start = time.perf_counter()
            try:
                if batch_three:
                    import signal
                    import sys
                    batch_argv = [sys.executable, "/opt/batch_runner.py",
                                  "--config", "/opt/model.candidate.json", "--view", str(view),
                                  "--tmp", tmp, "--target", str(target), "--seed", str(seed)]
                    # The driver spawns local GPU workers; kill its process group on timeout.
                    with subprocess.Popen(batch_argv, env=env, cwd=tmp, start_new_session=True) as proc:
                        try:
                            if proc.wait(timeout=config["timeout"]-75):
                                raise subprocess.CalledProcessError(proc.returncode, batch_argv)
                        except BaseException:
                            try:
                                os.killpg(proc.pid, signal.SIGKILL)
                            except ProcessLookupError:
                                pass
                            proc.wait(timeout=10)
                            raise
                else:
                    subprocess.run(argv, env=env, cwd=tmp, check=True, timeout=config["timeout"]-75)
            finally:
                stopped.set()
                sampler.join(timeout=10)
            result["cli_wall_s"] = time.perf_counter()-infer_start
            if batch_three:
                from runtime.utils.files import read_json
                result["batch_load"] = read_json(target / "batch-load.json")
                result["clips"] = []
                for name in BATCH_NAMES:
                    receipt = read_json(target / (name + ".json"))
                    clip = target / (name + ".mp4")
                    with clip.open("rb") as stream:
                        sha = hashlib.file_digest(stream, "sha256").hexdigest()
                    if sha != receipt["video_sha256"] or clip.stat().st_size != receipt["video_bytes"]:
                        raise RuntimeError(f"Batch output integrity failed: {name}")
                    result["clips"].append(receipt)
                if any(c["worker_pids"] != result["batch_load"]["worker_pids"] for c in result["clips"]):
                    raise RuntimeError("Batch did not reuse its original worker PIDs")
                if len({c["video_sha256"] for c in result["clips"]}) != 3:
                    raise RuntimeError("Batch outputs unexpectedly identical")
            else:
                result["video"] = inspect_video(output, seconds)
                with output.open("rb") as stream:
                    result["video_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
                result["video_bytes"] = output.stat().st_size
                shutil.copyfile(output, target / "video.mp4")
        result.update(status="passed", remote_wall_s=time.perf_counter()-began,
                      peak_vram_mib=[max(row[i] for row in samples) for i in range(4)] if samples else None,
                      sampled_peak_cgroup_memory_bytes=max(host_samples) if host_samples else None)
        atomic_json(target / "receipt.json", result)
        volume.commit()
        return result
    except BaseException as exc:
        if batch_three:
            from runtime.utils.files import read_json
            result["clips"] = [read_json(target / (name + ".json")) for name in BATCH_NAMES
                               if (target / (name + ".json")).is_file()]
        result.update(status="failed", error_type=type(exc).__name__,
                      remote_wall_s=time.perf_counter()-began)
        atomic_json(target / "failed-receipt.json", result)
        volume.commit()
        raise
