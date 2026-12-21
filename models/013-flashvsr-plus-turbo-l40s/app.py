import json
import os
import subprocess
import threading
import time
import uuid
from pathlib import Path

import modal

APP_NAME = "013-flashvsr-plus-turbo-l40s"
FLASHVSR_COMMIT = "b515ffc6dba57fdc9ad84c66cadd87d05f27590a"
VOLUME = modal.Volume.from_name("model-store", create_if_missing=False, version=2)
FLASH_ROOT_STR = "/opt/FlashVSR_Plus"
FLASH_ROOT = Path(FLASH_ROOT_STR)
MODEL_ROOT = Path("/volume/sr-models/flashvsr-plus")

IMAGE = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-cudnn-devel-ubuntu24.04")
    .apt_install(
        "python3", "python3-dev", "python3-pip", "python3-venv", "git", "ffmpeg",
        "build-essential", "ninja-build", "libgl1", "libglib2.0-0", "libsm6",
        "libxext6", "libxrender1", "libgomp1", "libnuma1", "ca-certificates",
    )
    .run_commands(
        "python3 -m venv /opt/venv",
        "ln -sf /opt/venv/bin/python /usr/local/bin/python",
        "/opt/venv/bin/python -m pip install --upgrade pip setuptools wheel",
        "/opt/venv/bin/python -m pip install torch==2.7.1+cu128 torchvision==0.22.1+cu128 --index-url https://download.pytorch.org/whl/cu128",
        "/opt/venv/bin/python -m pip install 'einops>=0.8' 'imageio>=2.37' 'imageio-ffmpeg>=0.6' 'numpy>=2.0' 'opencv-python-headless>=4.10' 'Pillow>=10.0' 'safetensors>=0.5' 'tqdm>=4.66' 'huggingface_hub>=0.28'",
        f"git clone --depth 1 https://github.com/OpenImagingLab/FlashVSR_Plus.git {FLASH_ROOT_STR}",
        f"cd {FLASH_ROOT_STR} && git fetch --depth 1 origin {FLASHVSR_COMMIT} && git checkout {FLASHVSR_COMMIT}",
        f"cd {FLASH_ROOT_STR} && /opt/venv/bin/python -m pip install -e . --no-deps",
        "CUDA_HOME=/usr/local/cuda MAX_JOBS=4 TORCH_CUDA_ARCH_LIST=8.9 /opt/venv/bin/python -m pip install flash-attn==2.7.4.post1 --no-build-isolation",
        f"/opt/venv/bin/python -m pip install -e {FLASH_ROOT_STR}/operators/flashvsr_attn --no-build-isolation --no-deps",
        "/opt/venv/bin/python -m pip install modal==1.7.1",
        f"cd {FLASH_ROOT_STR} && /opt/venv/bin/python -c 'import torch, flash_attn, flashvsr_attn; from inference.run_stream import main; print(\"torch\", torch.__version__, \"cuda\", torch.version.cuda, \"flash_attn\", flash_attn.__version__)'",
    )
    .env({
        "PATH": "/opt/venv/bin:/usr/local/cuda/bin:/usr/local/nvidia/bin:/usr/local/bin:/usr/bin:/bin",
        "VIRTUAL_ENV": "/opt/venv",
        "MAX_JOBS": "4",
        "TORCH_CUDA_ARCH_LIST": "8.9",
        "PYTHONPATH": FLASH_ROOT_STR,
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    })
)
PREP_IMAGE = IMAGE
app = modal.App(APP_NAME)


@app.function(image=PREP_IMAGE, volumes={"/volume": VOLUME}, cpu=4, memory=16384, timeout=3600, startup_timeout=600, retries=0)
def prepare_weights():
    from huggingface_hub import hf_hub_download

    MODEL_ROOT.mkdir(parents=True, exist_ok=True)
    files = (
        ("turbo/dit.safetensors", MODEL_ROOT / "turbo" / "dit.safetensors"),
        ("turbo/lq_proj_in.safetensors", MODEL_ROOT / "turbo" / "lq_proj_in.safetensors"),
        ("TCDecoder.ckpt", MODEL_ROOT / "TCDecoder.ckpt"),
    )
    assets = []
    for repo_file, target in files:
        if target.is_file() and target.stat().st_size > 10_000_000:
            assets.append({"file": repo_file, "status": "cached", "bytes": target.stat().st_size})
            continue
        started = time.perf_counter()
        path = hf_hub_download(
            repo_id="ruchangyao/FlashVSR_plus",
            filename=repo_file,
            local_dir=str(MODEL_ROOT),
        )
        size = Path(path).stat().st_size
        if size < 10_000_000:
            raise RuntimeError(f"Incomplete FlashVSR+ checkpoint: {path} ({size})")
        assets.append({"file": repo_file, "status": "downloaded", "bytes": size,
                       "seconds": round(time.perf_counter() - started, 3)})
    VOLUME.commit()
    return {"assets": assets, "total_bytes": sum(item["bytes"] for item in assets)}


@app.function(
    image=IMAGE,
    gpu="L40S",
    cpu=12,
    memory=65536,
    timeout=3600,
    startup_timeout=900,
    retries=0,
    max_containers=1,
    min_containers=0,
    buffer_containers=0,
    scaledown_window=10,
    single_use_containers=True,
    volumes={"/volume": VOLUME},
)
def upscale_video(input_key: str, output_key: str, decode_every: int, decoder_parallel_mode: str, cache_offload_mode: str):
    source = Path("/volume") / input_key.lstrip("/")
    target = Path("/volume") / output_key.lstrip("/")
    target.parent.mkdir(parents=True, exist_ok=True)
    if not source.is_file():
        raise FileNotFoundError(source)
    turbo_dir = MODEL_ROOT / "turbo"
    for path in (turbo_dir / "dit.safetensors", turbo_dir / "lq_proj_in.safetensors", MODEL_ROOT / "TCDecoder.ckpt"):
        if not path.is_file():
            raise FileNotFoundError(path)

    repo_ckpts = FLASH_ROOT / "ckpts"
    repo_ckpts.mkdir(exist_ok=True)
    turbo_link = repo_ckpts / "turbo"
    decoder_link = repo_ckpts / "TCDecoder.ckpt"
    if not turbo_link.exists():
        turbo_link.symlink_to(turbo_dir, target_is_directory=True)
    if not decoder_link.exists():
        decoder_link.symlink_to(MODEL_ROOT / "TCDecoder.ckpt")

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
                    ["nvidia-smi", "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
                    text=True, timeout=5,
                )
                samples.extend(tuple(map(int, line.split(","))) for line in raw.splitlines() if line.strip())
            except Exception:
                pass
            stop.wait(0.5)

    thread = threading.Thread(target=sample_gpu, daemon=True)
    thread.start()
    raw_output = target.with_name("output-raw-2176.mp4")
    log_path = target.with_suffix(".flashvsr.log")
    command = [
        "python", "-m", "inference.run_stream",
        "--input", str(source),
        "--mode", "turbo",
        "--output", str(raw_output),
        "--height", "2176",
        "--width", "3840",
        "--decode-every", str(decode_every),
        "--tiny-decoder-mode", decoder_parallel_mode,
        "--cache-offload-mode", cache_offload_mode,
        "--temporal-compression", "4",
        "--attn-kernel", "triton_block_sparse",
    ]
    started = time.perf_counter()
    try:
        with log_path.open("w", encoding="utf-8") as log:
            proc = subprocess.run(command, cwd=str(FLASH_ROOT), stdout=log,
                                  stderr=subprocess.STDOUT, text=True, timeout=3300, check=False)
        render_seconds = time.perf_counter() - started
        if proc.returncode != 0 or not raw_output.is_file() or raw_output.stat().st_size == 0:
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-16000:]
            raise RuntimeError(f"FlashVSR+ Turbo failed (exit={proc.returncode}):\n{tail}")
    finally:
        stop.set()
        thread.join(timeout=5)

    post_started = time.perf_counter()
    mux = subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(raw_output), "-i", str(source),
         "-vf", "crop=3840:2160:0:8", "-map", "0:v:0", "-map", "1:a?",
         "-c:v", "libx264", "-preset", "ultrafast", "-crf", "18", "-pix_fmt", "yuv420p",
         "-c:a", "copy", "-shortest", str(target)],
        text=True, capture_output=True, timeout=600, check=False,
    )
    if mux.returncode != 0 or not target.is_file() or target.stat().st_size == 0:
        raise RuntimeError(f"4K crop/audio mux failed: {mux.stderr[-4000:]}")
    post_seconds = time.perf_counter() - post_started
    VOLUME.commit()
    return {
        "backend": "FlashVSR+ Turbo Native",
        "flashvsr_commit": FLASHVSR_COMMIT,
        "gpu": gpu_info,
        "dtype": "BF16",
        "decode_every": decode_every,
        "tiny_decoder_parallel_mode": decoder_parallel_mode,
        "stream_cache_offload_mode": cache_offload_mode,
        "target_before_crop": "3840x2176",
        "output_resolution": "3840x2160",
        "render_wall_seconds": round(render_seconds, 3),
        "crop_audio_mux_seconds": round(post_seconds, 3),
        "input_bytes": source.stat().st_size,
        "output_bytes": target.stat().st_size,
        "peak_gpu_memory_mib": max((item[0] for item in samples), default=None),
        "mean_gpu_utilization_pct": round(sum(item[1] for item in samples) / len(samples), 2) if samples else None,
        "peak_gpu_utilization_pct": max((item[1] for item in samples), default=None),
        "gpu_sample_count": len(samples),
        "output_key": output_key,
        "log_key": str(log_path).replace("/volume/", "", 1),
    }


@app.local_entrypoint()
def main(input_path: str, output_path: str = "", decode_every: int = 28, decoder_parallel_mode: str = "auto", cache_offload_mode: str = "auto"):
    source = Path(input_path).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    run_id = uuid.uuid4().hex[:12]
    input_key = f"inference/sr-l40s-comparison/{run_id}/input.mp4"
    output_key = f"inference/sr-l40s-comparison/{run_id}/flashvsr-plus-turbo-4k.mp4"
    volume = modal.Volume.from_name("model-store", version=2)
    with volume.batch_upload() as batch:
        batch.put_file(str(source), input_key)

    prepare_started = time.perf_counter()
    assets = prepare_weights.remote()
    prepare_wall = time.perf_counter() - prepare_started
    call_started = time.perf_counter()
    result = upscale_video.remote(input_key, output_key, decode_every, decoder_parallel_mode, cache_offload_mode)
    result["gpu_call_wall_seconds"] = round(time.perf_counter() - call_started, 3)
    result["asset_prepare_wall_seconds"] = round(prepare_wall, 3)
    result["assets"] = assets
    result["run_id"] = run_id

    destination = Path(output_path).expanduser() if output_path else (
        Path(__file__).resolve().parents[2] / "outputs" / "sr-l40s-comparison-20261220" / f"flashvsr-plus-turbo-d{decode_every}-{decoder_parallel_mode}.mp4"
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("wb") as stream:
        for chunk in volume.read_file(output_key):
            stream.write(chunk)
    log_path = destination.with_suffix(".flashvsr.log")
    with log_path.open("wb") as stream:
        for chunk in volume.read_file(result["log_key"]):
            stream.write(chunk)
    metrics_path = destination.with_suffix(".metrics.json")
    metrics_path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))
    print(f"Output: {destination}")
    print(f"Metrics: {metrics_path}")
