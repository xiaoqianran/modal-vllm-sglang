import hashlib
from concurrent.futures import ThreadPoolExecutor
from tempfile import TemporaryDirectory
import json
import subprocess
import threading
import time
import uuid
from pathlib import Path

import modal

APP_NAME = "015-relayvsr-tela"
TELA_VERSION = "v0.5.26"
TELA_URL = f"https://github.com/sfumato-ai/tela/releases/download/{TELA_VERSION}/tela-linux-x86_64-cu134.tar.gz"
TELA_SHA256 = "72379e49013b21d967f68a9345c20fce5f6837e4ef264fb8cfe7caaa52f07195"

VOLUME = modal.Volume.from_name("model-store", create_if_missing=False, version=2)
MODEL_ROOT = Path("/volume/comfyui/models")


def weights(scale):
    if scale not in (2, 4):
        raise ValueError("RelayVSR scale must be 2 or 4")
    suffix = "x2_lightx2v" if scale == 2 else "x4"
    return (
        MODEL_ROOT / "diffusion_models" / f"relayvsr_{suffix}_int8_convrot.safetensors",
        MODEL_ROOT / "vae" / f"relayvsr_flash_vae_x{scale}_fp32.safetensors",
    )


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
def prepare_weights(scale: int = 2):
    from huggingface_hub import hf_hub_download, list_repo_files
    from shutil import copyfile

    repo = "Comfy-Org/RelayVSR"
    files = None
    downloaded = []
    for target in weights(scale):
        cached = target.is_file() and target.stat().st_size > 0
        if not cached:
            if files is None:
                files = list_repo_files(repo)
            name = next((f for f in files if Path(f).name == target.name), None)
            if not name:
                raise FileNotFoundError(target.name)
            source = hf_hub_download(repo, name)
            target.parent.mkdir(parents=True, exist_ok=True)
            temp = target.with_suffix(".part")
            copyfile(source, temp)
            temp.replace(target)
        downloaded.append({"file": str(target), "status": "cached" if cached else "downloaded",
                           "bytes": target.stat().st_size})
    VOLUME.commit()
    return {"assets": downloaded, "total_bytes": sum(x["bytes"] for x in downloaded)}


def probe(path):
    args = ["ffprobe", "-v", "error", "-show_entries",
            "stream=codec_type,codec_name,nb_frames", "-of", "json", str(path)]
    streams = json.loads(subprocess.check_output(args, timeout=60))["streams"]
    video = next(t for t in streams if t["codec_type"] == "video")
    audio = next((t["codec_name"] for t in streams if t["codec_type"] == "audio"), None)
    frames = video.get("nb_frames")
    if not frames or frames == "N/A":
        frames = subprocess.check_output([
            "ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets",
            "-show_entries", "stream=nb_read_packets", "-of", "csv=p=0", str(path),
        ], timeout=120)
    return int(frames), audio


def remux(*args):
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", *args],
                   check=True, timeout=180)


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
def upscale_video(input_key: str, output_key: str, scale: int = 2, submitted_at: float = 0,
                  second: tuple | None = None):
    jobs = [(input_key, output_key)]
    if second:
        if scale != 2 or second[1] == output_key:
            raise ValueError("Parallel renders require x2 and distinct output paths")
        jobs.append(second)

    def render(job):
        with TemporaryDirectory() as tmp:
            return render_one(*job, scale, submitted_at, Path(tmp))

    if second:
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(render, jobs))
    else:
        results = [render(jobs[0])]
    VOLUME.commit()
    return results if second else results[0]


def render_one(input_key, output_key, scale, submitted_at, work):
    entered_at = time.time()
    checkpoint, vae = weights(scale)
    source = Path("/volume") / input_key.lstrip("/")
    target = Path("/volume") / output_key.lstrip("/")
    target.parent.mkdir(parents=True, exist_ok=True)
    if not source.is_file():
        raise FileNotFoundError(source)
    if not checkpoint.is_file() or not vae.is_file():
        raise FileNotFoundError("RelayVSR checkpoint/VAE missing; run prepare_weights first.")

    # Tela 0.5.26 uses -shortest for audio copy and can truncate video.
    frames, audio = probe(source)
    video_in, video_out = source, target
    if audio:
        video_in = work / ("input" + source.suffix)
        video_out = work / "render.mp4"
        remux("-i", source, "-map", "0:v:0", "-c:v", "copy", video_in)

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
            stop.wait(0.1)

    thread = threading.Thread(target=sample_gpu, daemon=True)
    thread.start()
    log_path = target.with_suffix(".tela.log")
    command = [
        "tela", "render", "-i", str(video_in),
        "--upscaler", f"{checkpoint}:x{scale}:quant=int8:vae={vae}",
        "-o", str(video_out),
    ]
    started = time.perf_counter()
    try:
        with log_path.open("w", encoding="utf-8") as log:
            result = subprocess.run(
                command, stdout=log, stderr=subprocess.STDOUT,
                text=True, timeout=1100, check=False,
            )
        elapsed = time.perf_counter() - started
        if result.returncode != 0 or not video_out.is_file() or video_out.stat().st_size == 0:
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-12000:]
            raise RuntimeError(f"Tela RelayVSR failed (exit={result.returncode}):\n{tail}")
    finally:
        stop.set()
        thread.join(timeout=5)

    if audio:
        codec = "copy" if audio in {"aac", "mp3", "ac3", "eac3", "alac"} else "aac"
        remux("-i", video_out, "-i", source, "-map", "0:v:0", "-map", "1:a:0",
              "-c:v", "copy", "-c:a", codec, target)
    actual, output_audio = probe(target)
    if actual != frames or bool(audio) != bool(output_audio):
        target.unlink()
        raise RuntimeError(f"RelayVSR stream mismatch: {frames}/{audio} -> {actual}/{output_audio}")
    return {
        "frames": actual,
        "audio": output_audio,
        "backend": "Tela RelayVSR INT8",
        "gpu": gpu_info,
        "dispatch_to_entry_seconds": round(entered_at - submitted_at, 3) if submitted_at else None,
        "scale": f"x{scale}",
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


def weights_cached(paths):
    def present(path):
        key = path.relative_to("/volume").as_posix()
        try:
            return any(f.path == key and f.size > 0 for f in VOLUME.listdir(key))
        except (FileNotFoundError, modal.exception.NotFoundError):
            return False

    with ThreadPoolExecutor(max_workers=len(paths)) as pool:
        return all(pool.map(present, paths))


def write_video(destination, chunks, expected):
    digest = hashlib.sha256()
    temp = destination.with_name(f".{destination.name}.{uuid.uuid4().hex}.part")
    try:
        with temp.open("wb") as stream:
            for chunk in chunks:
                if stream.write(chunk) != len(chunk):
                    raise OSError("Short video write")
                digest.update(chunk)
            if stream.tell() != expected or not expected:
                raise OSError("Incomplete video transfer")
        temp.replace(destination)
        return digest.hexdigest()
    finally:
        temp.unlink(missing_ok=True)


@app.local_entrypoint()
def main(input_path: str, output_path: str = "", scale: int = 2, parallel: int = 2):
    paths = weights(scale)
    if parallel not in (1, 2):
        raise ValueError("parallel must be 1 or 2")
    width = parallel if scale == 2 else 1
    source = Path(input_path).expanduser().resolve()
    folder = source.is_dir()
    formats = {".mp4", ".mov", ".mkv", ".webm"}
    sources = sorted(f for f in source.iterdir() if f.is_file() and f.suffix.lower() in formats) if folder else [source]
    if not sources or not source.exists() or sources[0].suffix.lower() not in formats:
        raise ValueError("Expected a video or directory containing mp4, mov, mkv or webm files")
    root = Path(__file__).resolve().parents[2] / "outputs" / "relayvsr-tela"
    dest = Path(output_path).expanduser().resolve() if output_path else root
    if folder and dest == source:
        raise ValueError("Choose a separate output directory")
    jobs = []
    for item in sources:
        name = item.name if folder else item.stem
        out = dest / f"{name}_x{scale}.mp4" if folder or not output_path else dest
        if out == item or out.suffix.lower() != ".mp4":
            raise ValueError("Choose a distinct MP4 output")
        key = f"inference/relayvsr-tela/{uuid.uuid4().hex}"
        jobs.append((item, out, f"{key}/input{item.suffix.lower()}", f"{key}/output.mp4"))

    started = time.perf_counter()
    assets = {"cached": True} if weights_cached(paths) else prepare_weights.remote(scale)
    prepare_seconds = time.perf_counter() - started
    for i in range(0, len(jobs), width):
        group = jobs[i:i+width]
        with VOLUME.batch_upload() as batch:
            for item, _, input_key, _ in group:
                batch.put_file(str(item), input_key)
        second = group[1][2:] if len(group) == 2 else None
        gpu_started = time.perf_counter()
        result = upscale_video.remote(*group[0][2:], scale, time.time(), second)
        elapsed = round(time.perf_counter() - gpu_started, 3)
        for job, record in zip(group, result if second else [result], strict=True):
            _, destination, _, output_key = job
            record.update(run_id=output_key.split("/")[-2], gpu_call_wall_seconds=elapsed,
                          group_size=len(group), gpu_metrics_scope="device",
                          asset_prepare_wall_seconds=round(prepare_seconds, 3), assets=assets)
            save_result(destination, record)


def save_result(destination, result):
    destination.parent.mkdir(parents=True, exist_ok=True)
    result["sha256"] = write_video(destination, VOLUME.read_file(result["output_key"]),
                                   result["output_bytes"])
    with destination.with_suffix(".tela.log").open("wb") as stream:
        for chunk in VOLUME.read_file(result["log_key"]):
            stream.write(chunk)
    metrics_path = destination.with_suffix(".metrics.json")
    metrics_path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))
    print(f"Output: {destination}")
    print(f"Metrics: {metrics_path}")
