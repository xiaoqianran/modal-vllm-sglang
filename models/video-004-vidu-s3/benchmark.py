"""One-shot Vidu S3 Editing Pro acceptance (no serving or auto retry)."""
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import threading
import time
import wave

# Official v1.0.1 OCI source revision; upstream supports these explicit
# perf logger overrides even when the package is loaded as a namespace.
SGLANG_COMMIT = "48602b700b00aab999a28a1925c8012bec4c604a"


def perf_environment(directory):
    return {**os.environ, "SGLANG_GIT_COMMIT": SGLANG_COMMIT,
            "SGLANG_PERF_LOG_DIR": str(directory)}


def verify_perf_logger(directory):
    # Run inside the same interpreter as the native sglang entrypoint.
    interpreter = Path(shutil.which("sglang")).with_name("python")
    code = """
import os
from pathlib import Path
from sglang.multimodal_gen.runtime.utils import perf_logger as p
# Reproduce the namespace package condition from the failed GPU run.
p.sglang.__file__ = None
commit, directory = os.environ.pop('SGLANG_GIT_COMMIT'), os.environ.pop('SGLANG_PERF_LOG_DIR')
p.get_git_commit_hash.cache_clear()
try:
    p.get_git_commit_hash()
except TypeError:
    pass
else:
    raise RuntimeError('expected namespace regression was not reproduced')
os.environ.update(SGLANG_GIT_COMMIT=commit, SGLANG_PERF_LOG_DIR=directory)
p.get_git_commit_hash.cache_clear()
assert p.get_git_commit_hash() == commit
assert Path(p.get_diffusion_perf_log_dir()) == Path(directory).resolve()
print('namespace regression reproduced and both upstream env overrides verified')
"""
    result = run(str(interpreter), "-c", code, timeout=120, capture_output=True,
                 env=perf_environment(directory))
    return result.stdout.strip()


def run(*args, **kwargs):
    return subprocess.run(args, check=True, text=True, **kwargs)


def verified_paths(config, *, phase):
    from runtime.config.model_cache import verify_cache
    from runtime.config.model_spec import validate
    from runtime.utils.files import read_json
    paths, fingerprint = verify_cache(config, phase=phase)
    if config['operation'] != 'avatar-pro':
        return paths, fingerprint
    common = validate(read_json('/opt/model.editing.candidate.json'))
    if any(config[key] != common[key] for key in ('model', 'revision', 'model_storage')):
        raise RuntimeError('Avatar/common immutable model identity mismatch')
    common_paths, common_fp = verify_cache(common, phase=phase + '_common')
    paths.update(common_model=common_paths['model'], text_encoder=common_paths['text_encoder'],
                 video_vae=common_paths['video_vae'])
    combined = hashlib.sha256(json.dumps({'avatar': fingerprint, 'common': common_fp},
                                         sort_keys=True).encode()).hexdigest()
    return paths, combined


def environment_remote(portrait=None, speech=None):
    import importlib.metadata as md
    from runtime.config.model_spec import validate
    from runtime.utils.files import read_json

    config = validate(read_json("/opt/model.candidate.json"))
    paths, fingerprint = verified_paths(config, phase="cpu_preflight")
    version = md.version("sglang")
    if version != "1.0.1":
        raise RuntimeError(f"unexpected SGLang version {version}")
    for tool in ("sglang", "ffmpeg", "ffprobe", "nvidia-smi"):
        if tool == "nvidia-smi":  # host tool only exists on GPU allocation
            continue
        if not shutil.which(tool):
            raise RuntimeError(f"missing {tool}")
    help_text = run("sglang", "generate", "--help", timeout=90, capture_output=True).stdout
    options = ["--model-variant", "--num-gpus", "--num-frames", "--output-file-path",
               "--seed", "--prompt", "--model-path"]
    avatar = config["operation"] == "avatar-pro"
    options += ["--image-path", "--audio-path"] if avatar else ["--video-path"]
    for option in options:
        if option not in help_text:
            raise RuntimeError(f"missing CLI option {option}")
    with tempfile.TemporaryDirectory() as directory:
        view = model_view(paths, Path(directory), avatar=avatar)
        if not (view / "local/text_encoder/config.json").is_file():
            raise RuntimeError("missing T5 config")
        if avatar:
            media = avatar_fixture(Path(directory), portrait, speech)
        else:
            make_fixture(Path(directory) / "input.mp4")
            media = None
        perf_check = verify_perf_logger(Path(directory) / "perf-logs")
    return {"status": "passed", "fingerprint": fingerprint, "sglang": version,
            "perf_logger_check": perf_check, "sglang_commit": SGLANG_COMMIT,
            "operation": config["operation"], "media": media}


def model_view(paths, directory, *, avatar=False):
    root = directory / "model"
    root.mkdir()
    entries = {"model_index.json": "common_model", "lightvae": "common_model",
               "avatar-pro": "model", "refiner": "model", "audio_vae": "model"} if avatar else {
                   entry: "model" for entry in ("model_index.json", "editing-pro", "refiner", "lightvae")}
    for entry, component in entries.items():
        source = paths[component] / entry
        if not source.exists():
            raise RuntimeError(f"missing model view component {entry}")
        (root / entry).symlink_to(source, target_is_directory=source.is_dir())
    local = root / "local"
    local.mkdir()
    (local / "text_encoder").symlink_to(paths["text_encoder"], target_is_directory=True)
    (local / "video_vae").symlink_to(paths["video_vae"], target_is_directory=True)
    if avatar:
        (local / "wav2vec").symlink_to(paths["wav2vec"], target_is_directory=True)
    return root


def make_fixture(destination):
    run("ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "lavfi",
        "-i", "testsrc2=size=128x192:rate=24:duration=2", "-an", "-c:v",
        "libx264", "-pix_fmt", "yuv420p", str(destination), timeout=30)


def avatar_fixture(directory, portrait, speech):
    from PIL import Image
    if not isinstance(portrait, bytes) or not 0 < len(portrait) <= 10*1024*1024:
        raise ValueError('Avatar requires a bounded PNG portrait')
    with Image.open(io.BytesIO(portrait)) as image:
        if image.format != 'PNG' or not 64 <= min(image.size) <= max(image.size) <= 2048:
            raise ValueError('Avatar expected PNG portrait, 64..2048 pixels')
        dimensions = list(image.size)
        image.verify()
    if not isinstance(speech, bytes) or not 0 < len(speech) <= 1024*1024:
        raise ValueError('Avatar requires bounded PCM WAV speech')
    try:
        with wave.open(io.BytesIO(speech), 'rb') as audio:
            if (audio.getnchannels(), audio.getsampwidth(), audio.getframerate(), audio.getnframes()) != (1, 2, 48000, 144000):
                raise ValueError('Expected exactly 3s mono 48kHz PCM16 speech')
            samples = audio.readframes(audio.getnframes())
            if len(samples) != 288000 or not any(samples):
                raise ValueError('Speech is silent or truncated')
    except (wave.Error, EOFError) as exc:
        raise ValueError('Invalid PCM WAV speech') from exc
    (directory / 'portrait.png').write_bytes(portrait)
    (directory / 'speech.wav').write_bytes(speech)
    return {'portrait_sha256': hashlib.sha256(portrait).hexdigest(),
            'speech_sha256': hashlib.sha256(speech).hexdigest(),
            'portrait_dimensions': dimensions, 'speech_duration_s': 3, 'frames_requested': 73}


def inspect_video(path, *, avatar=False):
    info = json.loads(run("ffprobe", "-v", "error", "-show_streams", "-show_format",
                          "-of", "json", str(path), timeout=30, capture_output=True).stdout)
    streams = info["streams"]
    video = [item for item in streams if item["codec_type"] == "video"]
    audio = [item for item in streams if item["codec_type"] == "audio"]
    if len(video) != 1 or len(audio) != int(avatar) or len(streams) != 1 + int(avatar):
        raise RuntimeError("expected one Avatar video/audio pair" if avatar else "expected exactly one silent video stream")
    stream = video[0]
    duration = float(info["format"]["duration"])
    if not (1 <= duration <= 5 and int(stream["width"]) > 0 and int(stream["height"]) > 0):
        raise RuntimeError("unexpected output duration or resolution")
    if avatar:
        video_duration = float(stream.get("duration", duration))
        audio_duration = float(audio[0].get("duration", duration))
        if abs(video_duration - audio_duration) > 0.2 or not 2.9 <= audio_duration <= 3.2 or stream.get("nb_frames") != "73":
            raise RuntimeError("unexpected Avatar A/V timing or frame count")
    # Decode the complete video, not just its header.
    run("ffmpeg", "-v", "error", "-i", str(path), "-f", "null", "-", timeout=120)
    return {"duration_s": duration, "width": int(stream["width"]),
            "height": int(stream["height"]), "frames": stream.get("nb_frames"),
            "frame_rate": stream["avg_frame_rate"], "audio": avatar,
            "audio_duration_s": audio_duration if avatar else None}


def gpu_sample():
    result = run("nvidia-smi", "--query-gpu=name,memory.used,memory.total,driver_version",
                 "--format=csv,noheader,nounits", timeout=15, capture_output=True)
    rows = [row.strip().split(", ") for row in result.stdout.splitlines()]
    if len(rows) != 1 or rows[0][0] not in {"NVIDIA B200", "B200"}:
        raise RuntimeError(f"expected one B200; observed {rows}")
    name, used, total, driver = rows[0]
    return {"name": name, "used_mib": int(used), "total_mib": int(total), "driver": driver}


def container_memory_peak():
    """Cgroup accounted memory includes page cache, not exclusively process RSS."""
    for name in ("/sys/fs/cgroup/memory.peak", "/sys/fs/cgroup/memory/memory.max_usage_in_bytes"):
        try:
            return int(Path(name).read_text())
        except (OSError, ValueError):
            continue
    return None


def render_remote(run_id, expected_fingerprint, portrait=None, speech=None):
    from runtime.config.model_spec import validate
    from runtime.serving.modal_setup import model_volume
    from runtime.utils.files import read_json, atomic_json
    from runtime.utils.outputs import validate_path_component

    started = time.perf_counter()
    validate_path_component(run_id)
    config = validate(read_json("/opt/model.candidate.json"))
    gpu = gpu_sample()
    paths, fingerprint = verified_paths(config, phase="gpu_preflight")
    avatar = config["operation"] == "avatar-pro"
    if fingerprint != expected_fingerprint:
        raise RuntimeError("CPU/GPU cache fingerprint mismatch")
    target = Path("/data/model-results/vidu-s3") / run_id
    target.mkdir(parents=True, exist_ok=False)
    destination = target / "video.mp4"
    stopped = threading.Event()
    samples = [gpu["used_mib"]]
    def sample():
        while not stopped.wait(1):
            try:
                samples.append(gpu_sample()["used_mib"])
            except (OSError, RuntimeError, subprocess.SubprocessError):
                break
    sampler = threading.Thread(target=sample, daemon=True)
    with tempfile.TemporaryDirectory() as directory:
        directory = Path(directory)
        view = model_view(paths, directory, avatar=avatar)
        if avatar:
            media = avatar_fixture(directory, portrait, speech)
            for name in ("portrait.png", "speech.wav"):
                shutil.copyfile(directory / name, target / name)
            source_sha = media["portrait_sha256"]
            prompt = json.dumps([[0, 1.5, "Look directly at the camera and speak naturally with a friendly expression."],
                                 [1.5, 3, "Continue speaking, smile gently and nod slightly while looking at the camera."]])
            args = ["--image-path", str(directory / "portrait.png"), "--audio-path", str(directory / "speech.wav")]
            frames = 73
        else:
            source = directory / "input.mp4"
            make_fixture(source)
            shutil.copyfile(source, target / "input.mp4")
            source_sha = hashlib.sha256(source.read_bytes()).hexdigest()
            media = None
            prompt = ("<Video1> shows animated geometric color bars. Change the central "
                      "moving geometric shapes to soft blue and violet. Preserve the "
                      "original timing, movement, framing, and background layout. "
                      "Keep the same graphic style and smooth motion.")
            args = ["--video-path", str(source)]
            frames = 48
        sampler.start()
        infer_start = time.perf_counter()
        try:
            run("sglang", "generate", "--model-path", str(view),
                "--model-variant", config["operation"], *args,
                "--prompt", prompt, "--num-frames", str(frames), "--seed", "42",
                "--output-file-path", str(destination), "--num-gpus", "1",
                "--perf-dump-path", str(target / "perf.json"),
                timeout=1380, cwd=directory, env=perf_environment(target / "perf-logs"))
        except (subprocess.SubprocessError, OSError) as exc:
            # Preserve partial evidence even if the native runtime fails after save.
            stopped.set()
            sampler.join(timeout=16)
            try:
                partial = {"status": "failed", "stage": "native_cli",
                           "run_id": run_id, "fingerprint": fingerprint,
                           "error_type": type(exc).__name__,
                           "returncode": getattr(exc, "returncode", None),
                           "gpu": gpu, "peak_vram_mib": max(samples),
                           "gpu_samples": len(samples),
                           "cgroup_memory_peak_bytes": container_memory_peak(),
                           "cli_wall_s": time.perf_counter() - infer_start,
                           "source_sha256": source_sha, "media": media}
                if destination.is_file():
                    partial.update(video_bytes=destination.stat().st_size,
                                   unvalidated_video_sha256=hashlib.sha256(destination.read_bytes()).hexdigest())
                atomic_json(target / "failed-receipt.json", partial)
                model_volume().commit()
                print("VIDU_FAILED", json.dumps(partial), flush=True)
            except Exception as preservation_error:
                print("Unable to preserve failure receipt:", type(preservation_error).__name__, flush=True)
            raise
        finally:
            stopped.set()
            sampler.join(timeout=16)
        infer_s = time.perf_counter() - infer_start
    details = inspect_video(destination, avatar=avatar)
    digest = hashlib.sha256(destination.read_bytes()).hexdigest()
    if source_sha == digest:
        raise RuntimeError("unchanged original video returned")
    receipt = {"status": "passed", "fingerprint": fingerprint, "run_id": run_id,
               "gpu": gpu, "peak_vram_mib": max(samples), "gpu_samples": len(samples),
               "cli_wall_s": infer_s, "remote_wall_s": time.perf_counter()-started,
               "video_sha256": digest, "source_sha256": source_sha,
               "video_bytes": destination.stat().st_size, "video": details,
               "cgroup_memory_peak_bytes": container_memory_peak(),
               "engine_metrics": read_json(target / "perf.json") if (target / "perf.json").is_file() else None,
               "prompt": prompt, "seed": 42, "frames_requested": frames,
               "operation": config["operation"], "media": media}
    atomic_json(target / "receipt.json", receipt)
    model_volume().commit()
    print("VIDU_RESULT", json.dumps(receipt), flush=True)
    return receipt
