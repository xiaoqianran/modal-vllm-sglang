import hashlib
import json
import os
import subprocess
import threading
import time
import uuid
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory

import modal

TELA_VERSION = "v0.5.26"
TELA_URL = f"https://github.com/sfumato-ai/tela/releases/download/{TELA_VERSION}/tela-linux-x86_64-cu134.tar.gz"
TELA_SHA256 = "72379e49013b21d967f68a9345c20fce5f6837e4ef264fb8cfe7caaa52f07195"
VOLUME = modal.Volume.from_name("model-store", create_if_missing=False, version=2)
VOLUME_ROOT = Path("/volume")
MODEL_ROOT = VOLUME_ROOT / "comfyui" / "models"
BASE_IMAGE = modal.Image.from_registry("python:3.12-slim-trixie")
IMAGE = (
    BASE_IMAGE.apt_install(
        "curl", "ca-certificates", "ffmpeg", "libstdc++6", "libgcc-s1",
        "libgomp1", "libnuma1", "libatomic1", "libcurl4t64", "libssl3t64",
        "zlib1g", "libzstd1",
    )
    .pip_install("modal==1.7.1")
    .run_commands(
        "mkdir -p /opt/tela",
        f"curl -fL --retry 5 --retry-delay 2 -o /tmp/tela.tar.gz {TELA_URL}",
        f"echo '{TELA_SHA256}  /tmp/tela.tar.gz' | sha256sum -c -",
        "tar -xzf /tmp/tela.tar.gz -C /opt/tela",
        "TELA_BIN=$(find /opt/tela -type f -name tela | head -1); "
        "test -n \"$TELA_BIN\"; chmod +x \"$TELA_BIN\"; ln -sf \"$TELA_BIN\" /usr/local/bin/tela",
        "rm /tmp/tela.tar.gz",
    )
    .env({
        "PATH": "/opt/tela/bin:/usr/local/nvidia/bin:/usr/local/cuda/bin:/usr/local/bin:/usr/bin:/bin",
        "LD_LIBRARY_PATH": "/opt/tela/lib:/opt/tela/lib64:/usr/local/cuda/lib64:/usr/local/nvidia/lib64",
    })
)
PREP_IMAGE = BASE_IMAGE.pip_install("modal==1.7.1", "huggingface_hub>=0.34,<2")


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def volume_file(key):
    # SDK keys are relative to Volume root; reject traversal and Windows separators.
    raw = str(key)
    if "\\" in raw or ":" in raw:
        raise ValueError(f"Invalid Volume file key: {key}")
    raw = raw.lstrip("/")
    if not raw or any(part in ("", ".", "..") for part in raw.split("/")):
        raise ValueError(f"Invalid Volume file key: {key}")
    path = VOLUME_ROOT.joinpath(*raw.split("/"))
    if not path.resolve().is_relative_to(VOLUME_ROOT.resolve()):
        raise ValueError(f"Volume path escapes mount: {key}")
    return path


MAX_VIDEO_BYTES = 512 * 1024 * 1024
MAX_REFERENCE_BYTES = 32 * 1024 * 1024


def require_input(path, max_bytes=MAX_VIDEO_BYTES):
    if not path.is_file():
        raise FileNotFoundError(path)
    if not 0 < path.stat().st_size <= max_bytes:
        raise ValueError(f"Input must be 1..{max_bytes} bytes: {path}")


def ensure_output_available(path):
    for candidate in (path, path.with_suffix(".tela.log"), path.with_suffix(".metrics.json")):
        if candidate.exists():
            raise FileExistsError(f"Output or sidecar already exists: {candidate}")


def publish_receipt(target, result):
    receipt = target.with_suffix(".metrics.json")
    result["receipt_key"] = receipt.relative_to(VOLUME_ROOT).as_posix()
    temporary = receipt.with_name(receipt.name + "." + uuid.uuid4().hex)
    try:
        temporary.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        os.replace(temporary, receipt)
    finally:
        temporary.unlink(missing_ok=True)
    VOLUME.commit()


def asset_receipt(target):
    return target.with_name(target.name + ".tela-verified.json")


def prepare_assets(assets):
    from huggingface_hub import hf_hub_download

    results = []
    for repo, revision, name, target, size, digest in assets:
        target.parent.mkdir(parents=True, exist_ok=True)
        receipt = asset_receipt(target)
        downloaded = False
        if target.is_file() and target.stat().st_size == size:
            expected = {"sha256": digest, "bytes": size, "mtime_ns": target.stat().st_mtime_ns}
            try:
                verified = json.loads(receipt.read_text(encoding="utf-8")) == expected
            except (OSError, ValueError):
                verified = False
            if not verified and sha256(target) != digest:
                raise RuntimeError(f"Existing asset has wrong SHA256: {target}; repair it separately.")
        else:
            if target.exists():
                raise RuntimeError(f"Existing asset has wrong size: {target}; repair it separately.")
            # Download into a pinned sibling directory, then atomically install after verification.
            with TemporaryDirectory(prefix=".tela-download-", dir=target.parent) as stage:
                source = Path(hf_hub_download(repo_id=repo, filename=name, revision=revision,
                                              local_dir=stage))
                if source.stat().st_size != size or sha256(source) != digest:
                    raise RuntimeError(f"Pinned HF artifact does not match manifest: {repo}/{name}")
                os.replace(source, target)
            expected = {"sha256": digest, "bytes": size, "mtime_ns": target.stat().st_mtime_ns}
            downloaded = True
        if not receipt.is_file() or receipt.read_text(encoding="utf-8", errors="replace") != json.dumps(expected):
            tmp = receipt.with_name(receipt.name + "." + uuid.uuid4().hex)
            try:
                tmp.write_text(json.dumps(expected), encoding="utf-8")
                os.replace(tmp, receipt)
            finally:
                tmp.unlink(missing_ok=True)
        results.append({"file": str(target), "status": "downloaded" if downloaded else "cached",
                        "bytes": size, "sha256": digest, "revision": revision})
    VOLUME.commit()
    return {"assets": results, "total_bytes": sum(result["bytes"] for result in results)}


def require_assets(assets):
    for _, _, _, target, size, _ in assets:
        if not target.is_file() or target.stat().st_size != size:
            raise FileNotFoundError(f"Missing or invalid asset: {target}; run prepare_weights first.")


def media_info(path):
    data = json.loads(subprocess.run(
        ["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(path)],
        capture_output=True, text=True, check=True, timeout=30,
    ).stdout)
    streams = data["streams"]
    videos = [s for s in streams if s.get("codec_type") == "video"]
    if len(videos) != 1:
        raise ValueError("Expected exactly one video stream.")
    v = videos[0]
    fps = Fraction(v.get("avg_frame_rate", "0/1"))
    if fps <= 0:
        raise ValueError("Expected positive video frame rate.")
    return {"width": v["width"], "height": v["height"], "fps": str(fps),
            "audio_tracks": sum(s.get("codec_type") == "audio" for s in streams),
            "frames": int(v["nb_frames"]) if str(v.get("nb_frames", "")).isdigit() else None}


def validate_output(before, after, scale):
    if (after["width"], after["height"]) != (before["width"] * scale, before["height"] * scale):
        raise RuntimeError("Tela output dimensions differ from the requested scale.")
    if Fraction(before["fps"]) != Fraction(after["fps"]):
        raise RuntimeError("Tela output frame rate differs from source.")
    if before["audio_tracks"] != after["audio_tracks"]:
        raise RuntimeError("Tela output audio track count differs from source.")
    if before["frames"] is not None and after["frames"] is not None and before["frames"] != after["frames"]:
        raise RuntimeError("Tela output frame count differs from source.")


def render(command, source, temporary, log_path):
    gpu_info = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
        capture_output=True, text=True, check=True, timeout=30,
    ).stdout.strip()
    samples, stop = [], threading.Event()

    def sample_gpu():
        while not stop.is_set():
            try:
                raw = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
                    text=True, timeout=5,
                )
                samples.extend(tuple(map(int, line.split(","))) for line in raw.splitlines() if line.strip())
            except (OSError, ValueError, subprocess.SubprocessError):
                pass
            stop.wait(0.5)

    env = dict(os.environ, TELA_MODELS=str(MODEL_ROOT), COMFYUI_MODELS=str(MODEL_ROOT),
               TELA_OFFLINE="1", HF_HUB_OFFLINE="1")
    thread = threading.Thread(target=sample_gpu, daemon=True)
    thread.start()
    started = time.perf_counter()
    try:
        with log_path.open("w", encoding="utf-8") as log:
            result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT,
                                    timeout=1100, check=False, env=env)
        if result.returncode != 0 or not temporary.is_file() or temporary.stat().st_size == 0:
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-12000:]
            raise RuntimeError(f"Tela render failed (exit={result.returncode}):\n{tail}")
        return {
            "gpu": gpu_info, "render_wall_seconds": round(time.perf_counter() - started, 3),
            "input_bytes": source.stat().st_size, "output_bytes": temporary.stat().st_size,
            "peak_gpu_memory_mib": max((x[0] for x in samples), default=None),
            "mean_gpu_utilization_pct": round(sum(x[1] for x in samples) / len(samples), 2) if samples else None,
            "peak_gpu_utilization_pct": max((x[1] for x in samples), default=None),
            "gpu_sample_count": len(samples),
        }
    finally:
        stop.set()
        thread.join(timeout=6)


def download_output(volume, key, target, expected_bytes=None, expected_sha256=None):
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.stem + "." + uuid.uuid4().hex + ".partial" + target.suffix)
    try:
        with temporary.open("wb") as stream:
            for chunk in volume.read_file(key):
                stream.write(chunk)
        if expected_bytes is not None and temporary.stat().st_size != expected_bytes:
            raise RuntimeError("Downloaded artifact size mismatch.")
        if expected_sha256 is not None and sha256(temporary) != expected_sha256:
            raise RuntimeError("Downloaded artifact SHA256 mismatch.")
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)


def finish_local(volume, result, destination, run_id, prepare_seconds, gpu_seconds, assets):
    ensure_output_available(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    result.update(run_id=run_id, asset_prepare_wall_seconds=round(prepare_seconds, 3),
                  gpu_call_wall_seconds=round(gpu_seconds, 3), assets=assets)
    with TemporaryDirectory(prefix=".tela-result-", dir=destination.parent) as stage:
        staged = Path(stage) / destination.name
        download_output(volume, result["output_key"], staged, result["output_bytes"], result["output_sha256"])
        download_output(volume, result["log_key"], staged.with_suffix(".tela.log"))
        staged.with_suffix(".metrics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        ensure_output_available(destination)
        published = []
        try:
            for suffix in (".tela.log", ".metrics.json", destination.suffix):
                output = destination.with_suffix(suffix)
                os.replace(staged.with_suffix(suffix), output)
                published.append(output)
        except OSError:
            for output in published:
                output.unlink(missing_ok=True)
            raise
    print(json.dumps(result, indent=2), flush=True)
    print(f"Output: {destination}", flush=True)


GPU_OPTIONS = dict(image=IMAGE, gpu="L40S", cpu=8, memory=65536, timeout=1200,
                   startup_timeout=600, retries=0, min_containers=0, buffer_containers=0,
                   single_use_containers=True, max_containers=1, scaledown_window=10,
                   volumes={"/volume": VOLUME})

APP_NAME = "018-seedvr2-3b-int8-tela"
REPO = "Comfy-Org/SeedVR2"
REVISION = "a31b4bb015e3c4c5e0f518cfbe071c808e3929ce"
CHECKPOINT_PATH = MODEL_ROOT / "diffusion_models/seedvr2_3b_int8_convrot.safetensors"
VAE_PATH = MODEL_ROOT / "vae/seedvr2_ema_vae_fp16.safetensors"
ASSETS = (
    (REPO, REVISION, "diffusion_models/seedvr2_3b_int8_convrot.safetensors", CHECKPOINT_PATH,
     3458259704, "c3dec8bcc5916843a8a858572970597462e1f2dc598d6dfd818f6cd40f53a157"),
    (REPO, REVISION, "vae/seedvr2_ema_vae_fp16.safetensors", VAE_PATH,
     501324814, "20678548f420d98d26f11442d3528f8b8c94e57ee046ef93dbb7633da8612ca1"),
)
app = modal.App(APP_NAME)


@app.function(image=PREP_IMAGE, volumes={"/volume": VOLUME}, cpu=4, memory=8192,
              timeout=3600, startup_timeout=600, retries=0, max_containers=1)
def prepare_weights():
    return prepare_assets(ASSETS)


def build_command(source, target, scale=2):
    if scale != 2:
        raise ValueError("SeedVR2 3B INT8 integration currently pins x2 scale.")
    return ["tela", "render", "-i", str(source), "--upscaler",
            f"{CHECKPOINT_PATH}:x2:quant=int8:vae={VAE_PATH}", "-o", str(target)]


@app.function(**GPU_OPTIONS)
def upscale_video(input_key: str, output_key: str, scale: int = 2):
    if scale != 2:
        raise ValueError("SeedVR2 3B INT8 integration currently pins x2 scale.")
    source, target = volume_file(input_key), volume_file(output_key)
    if source == target or target.suffix.lower() != ".mp4" or target.exists():
        raise ValueError("Output must be a new MP4 distinct from the source.")
    require_input(source)
    ensure_output_available(target)
    before = media_info(source)
    if before["audio_tracks"] > 1:
        raise ValueError("Multiple input audio tracks are not supported by this adapter.")
    require_assets(ASSETS)
    target.parent.mkdir(parents=True, exist_ok=True)
    intermediate = target.with_name(target.stem + ".render-" + uuid.uuid4().hex + ".mp4")
    log_path = target.with_suffix(".tela.log")
    try:
        result = render(build_command(source, intermediate, scale), source, intermediate, log_path)
        after = media_info(intermediate)
        validate_output(before, after, scale)
        digest = sha256(intermediate)
        os.replace(intermediate, target)
    finally:
        intermediate.unlink(missing_ok=True)
    result.update(backend="Tela SeedVR2 3B INT8-ConvRot", tela_version=TELA_VERSION,
                  scale="x2", input_media=before, output_media=after, output_sha256=digest,
                  output_key=output_key, log_key=log_path.relative_to(VOLUME_ROOT).as_posix())
    publish_receipt(target, result)
    return result


@app.local_entrypoint()
def main(input_path: str, output_path: str = "", scale: int = 2):
    source = Path(input_path).expanduser().resolve()
    require_input(source)
    if source.suffix.lower() not in {".mp4", ".mov", ".mkv", ".webm"}:
        raise ValueError("Expected a video file: mp4, mov, mkv or webm.")
    if scale != 2:
        raise ValueError("Only x2 is enabled.")
    run_id = uuid.uuid4().hex[:12]
    destination = Path(output_path).expanduser().resolve() if output_path else (
        Path(__file__).resolve().parents[2] / "outputs" / APP_NAME / f"{source.stem}_x2_{run_id}.mp4"
    )
    if destination.suffix.lower() != ".mp4" or destination == source:
        raise ValueError("Output must be a distinct MP4.")
    ensure_output_available(destination)
    input_key = f"inference/{APP_NAME}/{run_id}/input{source.suffix.lower()}"
    output_key = f"inference/{APP_NAME}/{run_id}/output.mp4"
    volume = modal.Volume.from_name("model-store", create_if_missing=False, version=2)
    with volume.batch_upload() as batch:
        batch.put_file(str(source), input_key)
    started = time.perf_counter()
    assets = prepare_weights.remote()
    prep_seconds = time.perf_counter() - started
    started = time.perf_counter()
    result = upscale_video.remote(input_key, output_key, scale)
    finish_local(volume, result, destination, run_id, prep_seconds, time.perf_counter() - started, assets)
