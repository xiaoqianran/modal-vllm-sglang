import json
import os
import subprocess
import threading
import time
import uuid
from pathlib import Path

import modal

APP_NAME = "012-lightx2v-relayvsr-x2-l40s"
LIGHTX2V_COMMIT = "a013679eae617b47e5db207b253d8f018297e172"
VOLUME = modal.Volume.from_name("model-store", create_if_missing=False, version=2)
LX_ROOT_STR = "/opt/LightX2V"
LX_ROOT = Path(LX_ROOT_STR)
MODEL_ROOT = Path("/volume/sr-models/relayvsr-x2")

IMAGE = (
    modal.Image.from_registry("lightx2v/lightx2v:26062001-cu130")
    .apt_install("git", "ffmpeg", "ca-certificates")
    .pip_install("modal==1.7.1")
    .run_commands(
        f"git clone --depth 1 https://github.com/ModelTC/LightX2V.git {LX_ROOT_STR}",
        f"cd {LX_ROOT_STR} && git fetch --depth 1 origin {LIGHTX2V_COMMIT} && git checkout {LIGHTX2V_COMMIT}",
        f"python -m pip install -e {LX_ROOT_STR} --no-deps",
        "python -m pip install 'huggingface_hub>=0.34,<2' 'av>=17' decord imageio-ffmpeg 'pillow-heif>=1.0'",
        f"cd {LX_ROOT_STR} && python -c 'import torch, lightx2v; from lightx2v.utils.cli import parse_cli_inputs; print(\"torch\", torch.__version__, \"cuda\", torch.version.cuda)'",
    )
    .env({
        "PYTHONPATH": LX_ROOT_STR,
        "TOKENIZERS_PARALLELISM": "false",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "PYTORCH_ALLOC_CONF": "expandable_segments:True",
        "DTYPE": "BF16",
        "SENSITIVE_LAYER_DTYPE": "None",
        "PROFILING_DEBUG_LEVEL": "2",
    })
)
PREP_IMAGE = IMAGE.pip_install("huggingface_hub>=0.34,<2")
app = modal.App(APP_NAME)


@app.function(image=PREP_IMAGE, volumes={"/volume": VOLUME}, cpu=4, memory=16384, timeout=3600, startup_timeout=600, retries=0)
def prepare_weights():
    from huggingface_hub import hf_hub_download

    MODEL_ROOT.mkdir(parents=True, exist_ok=True)
    assets = []
    for filename in ("wan_x2.safetensors", "flash_x2.safetensors"):
        target = MODEL_ROOT / filename
        if target.is_file() and target.stat().st_size > 10_000_000:
            assets.append({"file": filename, "status": "cached", "bytes": target.stat().st_size})
            continue
        started = time.perf_counter()
        path = hf_hub_download(
            repo_id="lightx2v/RelayVSR_X2",
            filename=filename,
            local_dir=str(MODEL_ROOT),
        )
        size = Path(path).stat().st_size
        if size < 10_000_000:
            raise RuntimeError(f"Incomplete RelayVSR checkpoint: {path} ({size})")
        assets.append({"file": filename, "status": "downloaded", "bytes": size,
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
def upscale_video(input_key: str, output_key: str, clip_len: int, queue_size: int, encoder_threads: int):
    source = Path("/volume") / input_key.lstrip("/")
    target = Path("/volume") / output_key.lstrip("/")
    target.parent.mkdir(parents=True, exist_ok=True)
    if not source.is_file():
        raise FileNotFoundError(source)
    for name in ("wan_x2.safetensors", "flash_x2.safetensors"):
        if not (MODEL_ROOT / name).is_file():
            raise FileNotFoundError(MODEL_ROOT / name)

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
    raw_output = target.with_name("output-raw.mp4")
    log_path = target.with_suffix(".lightx2v.log")
    env = os.environ.copy()
    env.update({
        "lightx2v_path": str(LX_ROOT),
        "model_path": str(MODEL_ROOT),
        "PYTHONPATH": LX_ROOT_STR,
        "CUDA_VISIBLE_DEVICES": "0",
        "DTYPE": "BF16",
        "SENSITIVE_LAYER_DTYPE": "None",
        "PROFILING_DEBUG_LEVEL": "2",
        "TOKENIZERS_PARALLELISM": "false",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "PYTORCH_ALLOC_CONF": "expandable_segments:True",
    })
    config = json.loads((LX_ROOT / "configs/relayvsr/relayvsr_x2.json").read_text(encoding="utf-8"))
    config.update({"clip_len": clip_len, "queue_size": queue_size, "encoder_threads": encoder_threads})
    config_path = target.with_suffix(".relay-config.json")
    config_path.write_text(json.dumps(config), encoding="utf-8")
    command = [
        "bash", "-lc",
        f"source {LX_ROOT}/scripts/base/base.sh && python -m lightx2v.infer "
        f"--model_cls relayvsr_x2 --task sr --model_path {MODEL_ROOT} "
        f"--config_json {config_path} "
        f"--video_path {source} --sr_ratio 2 --save_result_path {raw_output} --seed 42",
    ]
    started = time.perf_counter()
    try:
        with log_path.open("w", encoding="utf-8") as log:
            proc = subprocess.run(command, cwd=str(LX_ROOT), env=env, stdout=log,
                                  stderr=subprocess.STDOUT, text=True, timeout=3300, check=False)
        render_seconds = time.perf_counter() - started
        if proc.returncode != 0 or not raw_output.is_file() or raw_output.stat().st_size == 0:
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-16000:]
            raise RuntimeError(f"LightX2V RelayVSR failed (exit={proc.returncode}):\n{tail}")
    finally:
        stop.set()
        thread.join(timeout=5)

    mux_started = time.perf_counter()
    mux = subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(raw_output), "-i", str(source),
         "-map", "0:v:0", "-map", "1:a?", "-c:v", "copy", "-c:a", "copy", "-shortest", str(target)],
        text=True, capture_output=True, timeout=300, check=False,
    )
    if mux.returncode != 0 or not target.is_file() or target.stat().st_size == 0:
        raise RuntimeError(f"Audio mux failed: {mux.stderr[-4000:]}")
    mux_seconds = time.perf_counter() - mux_started
    VOLUME.commit()
    return {
        "backend": "LightX2V RelayVSR_X2",
        "lightx2v_commit": LIGHTX2V_COMMIT,
        "gpu": gpu_info,
        "dtype": "BF16",
        "clip_len": clip_len,
        "queue_size": queue_size,
        "encoder_threads": encoder_threads,
        "scale": "x2",
        "output_resolution": "3840x2160",
        "render_wall_seconds": round(render_seconds, 3),
        "audio_mux_seconds": round(mux_seconds, 3),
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
def main(input_path: str, output_path: str = "", clip_len: int = 16, queue_size: int = 16, encoder_threads: int = 16):
    source = Path(input_path).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    run_id = uuid.uuid4().hex[:12]
    input_key = f"inference/sr-l40s-comparison/{run_id}/input.mp4"
    output_key = f"inference/sr-l40s-comparison/{run_id}/relayvsr-x2.mp4"
    volume = modal.Volume.from_name("model-store", version=2)
    with volume.batch_upload() as batch:
        batch.put_file(str(source), input_key)

    prepare_started = time.perf_counter()
    assets = prepare_weights.remote()
    prepare_wall = time.perf_counter() - prepare_started
    call_started = time.perf_counter()
    result = upscale_video.remote(input_key, output_key, clip_len, queue_size, encoder_threads)
    result["gpu_call_wall_seconds"] = round(time.perf_counter() - call_started, 3)
    result["asset_prepare_wall_seconds"] = round(prepare_wall, 3)
    result["assets"] = assets
    result["run_id"] = run_id

    destination = Path(output_path).expanduser() if output_path else (
        Path(__file__).resolve().parents[2] / "outputs" / "sr-l40s-comparison-20261220" / f"relayvsr-x2-c{clip_len}-q{queue_size}.mp4"
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("wb") as stream:
        for chunk in volume.read_file(output_key):
            stream.write(chunk)
    log_path = destination.with_suffix(".lightx2v.log")
    with log_path.open("wb") as stream:
        for chunk in volume.read_file(result["log_key"]):
            stream.write(chunk)
    metrics_path = destination.with_suffix(".metrics.json")
    metrics_path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))
    print(f"Output: {destination}")
    print(f"Metrics: {metrics_path}")
