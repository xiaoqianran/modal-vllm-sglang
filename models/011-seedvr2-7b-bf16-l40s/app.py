import json
import subprocess
import threading
import time
import uuid
from pathlib import Path

import modal

APP_NAME = "011-seedvr2-7b-bf16-l40s"
TELA_VERSION = "v0.5.25"
TELA_URL = f"https://github.com/sfumato-ai/tela/releases/download/{TELA_VERSION}/tela-linux-x86_64-cu134.tar.gz"
TELA_SHA256 = "62d5e86b78e9e5e2c40c1a6c0acdfcefac2e2d70e2834cec06b63f621abf3a59"

VOLUME = modal.Volume.from_name("model-store", create_if_missing=False, version=2)
MODEL_ROOT = Path("/volume/comfyui/models")
CHECKPOINT_PATH = MODEL_ROOT / "diffusion_models" / "seedvr2_7b_sharp_fp16.safetensors"
VAE_PATH = MODEL_ROOT / "vae" / "seedvr2_ema_vae_fp16.safetensors"

IMAGE = (
    modal.Image.from_registry("python:3.12-slim-trixie")
    .apt_install(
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
        "test -n \"$TELA_BIN\"; chmod +x \"$TELA_BIN\"; "
        "ln -sf \"$TELA_BIN\" /usr/local/bin/tela",
    )
    .env({
        "PATH": "/opt/tela/bin:/usr/local/nvidia/bin:/usr/local/cuda/bin:/usr/local/bin:/usr/bin:/bin",
        "LD_LIBRARY_PATH": "/opt/tela/lib:/opt/tela/lib64:/usr/local/cuda/lib64:/usr/local/nvidia/lib64",
    })
)
PREP_IMAGE = IMAGE.pip_install("huggingface_hub>=0.34,<2")
app = modal.App(APP_NAME)


@app.function(image=PREP_IMAGE, volumes={"/volume": VOLUME}, cpu=4, memory=8192, timeout=3600, startup_timeout=600, retries=0)
def prepare_weights():
    from huggingface_hub import hf_hub_download

    files = (
        ("diffusion_models/seedvr2_7b_sharp_fp16.safetensors", CHECKPOINT_PATH),
        ("vae/seedvr2_ema_vae_fp16.safetensors", VAE_PATH),
    )
    downloaded = []
    for repo_file, target in files:
        if target.is_file() and target.stat().st_size > 100_000_000:
            downloaded.append({"file": str(target), "status": "cached", "bytes": target.stat().st_size})
            continue
        started = time.perf_counter()
        result = hf_hub_download(
            repo_id="Comfy-Org/SeedVR2",
            filename=repo_file,
            local_dir=str(MODEL_ROOT),
        )
        size = Path(result).stat().st_size
        if size < 100_000_000:
            raise RuntimeError(f"Incomplete SeedVR2 asset: {result} ({size} bytes)")
        downloaded.append({
            "file": str(target),
            "status": "downloaded",
            "bytes": size,
            "seconds": round(time.perf_counter() - started, 3),
        })
    VOLUME.commit()
    return {"assets": downloaded, "total_bytes": sum(x["bytes"] for x in downloaded)}


@app.function(
    image=IMAGE,
    gpu="L40S",
    cpu=8,
    memory=65536,
    timeout=1200,
    startup_timeout=600,
    retries=0,
    min_containers=0,
    buffer_containers=0,
    single_use_containers=True,
    max_containers=1,
    scaledown_window=10,
    volumes={"/volume": VOLUME},
)
def upscale_video(input_key: str, output_key: str, scale: int = 2):
    if scale != 2:
        raise ValueError("SeedVR2 7B BF16 integration currently pins x2 scale.")
    source = Path("/volume") / input_key.lstrip("/")
    target = Path("/volume") / output_key.lstrip("/")
    target.parent.mkdir(parents=True, exist_ok=True)
    if not source.is_file():
        raise FileNotFoundError(source)
    if not CHECKPOINT_PATH.is_file() or not VAE_PATH.is_file():
        raise FileNotFoundError("SeedVR2 checkpoint/VAE missing; run prepare_weights first.")

    gpu_info = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
        text=True, capture_output=True, check=True, timeout=30,
    ).stdout.strip()
    samples = []
    stop = threading.Event()

    def sample_gpu():
        while not stop.is_set():
            try:
                raw = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=memory.used,utilization.gpu",
                     "--format=csv,noheader,nounits"],
                    text=True, timeout=5,
                )
                samples.extend(tuple(map(int, line.split(","))) for line in raw.splitlines() if line.strip())
            except Exception:
                pass
            stop.wait(0.5)

    thread = threading.Thread(target=sample_gpu, daemon=True)
    thread.start()
    log_path = target.with_suffix(".tela.log")
    command = [
        "tela", "render", "-i", str(source),
        "--upscaler", f"{CHECKPOINT_PATH}:x2:quant=bf16:vae={VAE_PATH}",
        "-o", str(target),
    ]
    started = time.perf_counter()
    try:
        with log_path.open("w", encoding="utf-8") as log:
            result = subprocess.run(
                command, stdout=log, stderr=subprocess.STDOUT,
                text=True, timeout=1100, check=False,
            )
        elapsed = time.perf_counter() - started
        if result.returncode != 0 or not target.is_file() or target.stat().st_size == 0:
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-12000:]
            raise RuntimeError(f"Tela SeedVR2 failed (exit={result.returncode}):\n{tail}")
    finally:
        stop.set()
        thread.join(timeout=5)

    VOLUME.commit()
    return {
        "backend": "Tela SeedVR2 7B Sharp BF16",
        "gpu": gpu_info,
        "scale": "x2",
        "render_wall_seconds": round(elapsed, 3),
        "input_bytes": source.stat().st_size,
        "output_bytes": target.stat().st_size,
        "peak_gpu_memory_mib": max((x[0] for x in samples), default=None),
        "mean_gpu_utilization_pct": round(sum(x[1] for x in samples) / len(samples), 2) if samples else None,
        "peak_gpu_utilization_pct": max((x[1] for x in samples), default=None),
        "gpu_sample_count": len(samples),
        "output_key": output_key,
        "log_key": str(log_path).replace("/volume/", "", 1),
    }


@app.local_entrypoint()
def main(input_path: str, output_path: str = "", scale: int = 2):
    source = Path(input_path).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    if source.suffix.lower() not in {".mp4", ".mov", ".mkv", ".webm"}:
        raise ValueError("Input must be a video file: mp4, mov, mkv or webm.")
    if scale != 2:
        raise ValueError("Only x2 is enabled in this L40S BF16 integration.")

    run_id = uuid.uuid4().hex[:12]
    input_key = f"inference/seedvr2-7b-bf16-l40s/{run_id}/input{source.suffix.lower()}"
    output_key = f"inference/seedvr2-7b-bf16-l40s/{run_id}/output.mp4"
    volume = modal.Volume.from_name("model-store", version=2)

    print(f"Run ID: {run_id}", flush=True)
    with volume.batch_upload() as batch:
        batch.put_file(str(source), input_key)

    prepare_started = time.perf_counter()
    assets = prepare_weights.remote()
    prepare_seconds = time.perf_counter() - prepare_started
    print(json.dumps(assets), flush=True)
    gpu_started = time.perf_counter()
    result = upscale_video.remote(input_key, output_key, scale)
    result["gpu_call_wall_seconds"] = round(time.perf_counter() - gpu_started, 3)
    result.update({
        "run_id": run_id,
        "asset_prepare_wall_seconds": round(prepare_seconds, 3),
        "assets": assets,
    })

    destination = Path(output_path).expanduser() if output_path else (
        Path(__file__).resolve().parents[2] / "outputs" / "seedvr2-7b-bf16-l40s" / f"{source.stem}_x2.mp4"
    )
    destination.parent.mkdir(parents=True, exist_ok=True)

    with destination.open("wb") as stream:
        for chunk in volume.read_file(output_key):
            stream.write(chunk)
    with destination.with_suffix(".tela.log").open("wb") as stream:
        for chunk in volume.read_file(result["log_key"]):
            stream.write(chunk)
    metrics_path = destination.with_suffix(".metrics.json")
    metrics_path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))
    print(f"Output: {destination}")
    print(f"Metrics: {metrics_path}")
