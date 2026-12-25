import hashlib
import json
import os
import re
import subprocess
import tempfile
import threading
import time
import uuid
from pathlib import Path

import modal

APP_NAME = "019-viggle-remake-tela"
TELA_VERSION = "v0.5.26"
TELA_URL = f"https://github.com/sfumato-ai/tela/releases/download/{TELA_VERSION}/tela-linux-x86_64-cu134.tar.gz"
TELA_SHA256 = "72379e49013b21d967f68a9345c20fce5f6837e4ef264fb8cfe7caaa52f07195"
VOLUME_NAME = "model-store"
VOLUME_ROOT = Path("/volume")
MODEL_ROOT = VOLUME_ROOT / "comfyui/models"
HF_ROOT = VOLUME_ROOT / "comfyui/hf"
RUN_ROOT = "inference/viggle-remake-tela"
VIGGLE_REPO = "Viggle/Viggle-Remake"
VIGGLE_REV = "7e5be143702dd53b9154482de673b8519ed2d4d6"
H3_REPO = "Comfy-Org/MiniMax-H3"
H3_REV = "7361244d1a5a44bb6d1b3e72b9b2fe3d7bba968e"
EDIT_KNOTS = "1.0,0.983607,0.96,0.923077,0.857143,0.705882,0.0"
VIDEO_SUFFIXES = {".mp4", ".mov", ".mkv", ".webm"}
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp"}
MAX_INPUT_BYTES = 512 * 1024**2

# Tuple fields: repo, revision, repo filename, shared models-relative path, bytes, LFS SHA256.
SHARED_ASSETS = {
    "text": (H3_REPO, H3_REV, "text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors",
             "text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors",
             27141342152, "bc2ced0fbea64757fa9acddccfc0b3f4819d1dcf1da6c124d690d368be283923"),
    "video_vae": (H3_REPO, H3_REV, "vae/minimax_h3_video_vae_int8_convrot.safetensors",
                  "vae/minimax_h3_video_vae_int8_convrot.safetensors",
                  2811065184, "52a2c8c73583c86e4f41cdcce3a6ad0ea562987bc0bf3d60a0cef5f5c8e60c0e"),
    "audio_vae": (H3_REPO, H3_REV, "vae/minimax_h3_audio_vae_fp32.safetensors",
                  "vae/minimax_h3_audio_vae_fp32.safetensors",
                  605254808, "8e505d95dd1561d47abd43d4238fd40d9bb1ae9e147ed0a4cba778d76ae4db48"),
}
CHECKPOINT_SHA = {
    "swap": "7ba8cf79f8f09944f743f99b69d85300a70a4bc9493156cb1fff3a68a9716a47",
    "edit": "ff13b0b61d1e0e702e21de6a2bbc284b9e0006a31f3cd047daec303dab6b3155",
}


def assets(mode: str):
    if mode not in CHECKPOINT_SHA:
        raise ValueError("mode must be swap or edit")
    filename = f"viggle_remake_{mode}_pruned_int8_convrot.safetensors"
    return {"checkpoint": (VIGGLE_REPO, VIGGLE_REV, f"int8/{filename}",
                           f"diffusion_models/{filename}", 20970379616, CHECKPOINT_SHA[mode]),
            **SHARED_ASSETS}


def sha256(path: Path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def asset_path(path: Path, spec):
    resolved = path.resolve(strict=True)
    if not any(resolved.is_relative_to(root.resolve()) for root in (MODEL_ROOT, HF_ROOT)):
        raise ValueError("Asset path escapes model-store")
    if path.name != Path(spec[2]).name or path.stat().st_size != spec[4]:
        raise ValueError("Asset path or size does not match pinned spec")
    return resolved


def verify_asset(path, spec, pinned_snapshot=False):
    # A pinned HF snapshot has a revision-bound name; its verified receipt can avoid
    # rereading 20+ GB on subsequent calls when resolved file metadata is unchanged.
    # A mutable legacy shared path is deliberately hashed each time.
    try:
        resolved = asset_path(path, spec)
    except (OSError, ValueError):
        return False
    digest = spec[5]
    stat = resolved.stat()
    data = {"resolved": str(resolved), "bytes": stat.st_size,
            "mtime_ns": stat.st_mtime_ns, "sha256": digest}
    receipt = HF_ROOT / ".viggle-verified" / f"{digest}.json"
    if pinned_snapshot:
        try:
            if json.loads(receipt.read_text(encoding="utf-8")) == data:
                return True
        except (OSError, ValueError):
            pass
    if sha256(resolved) != digest:
        return False
    if pinned_snapshot:
        receipt.parent.mkdir(parents=True, exist_ok=True)
        partial = receipt.with_name(receipt.name + "." + uuid.uuid4().hex + ".part")
        try:
            partial.write_text(json.dumps(data), encoding="utf-8")
            partial.replace(receipt)
        finally:
            partial.unlink(missing_ok=True)
    return True


def prepare_asset(spec, download):
    repo, revision, filename, shared_name, expected_size, digest = spec
    roots = [HF_ROOT, HF_ROOT / "hub"]
    model_cache = repo.replace("/", "--")
    snapshots = [root / ("models--" + model_cache) / "snapshots" / revision / filename for root in roots]
    for path in snapshots:
        if verify_asset(path, spec, pinned_snapshot=True):
            return {"path": str(path), "sha256": digest, "bytes": expected_size, "status": "cached"}
    path = MODEL_ROOT / shared_name
    if verify_asset(path, spec):
        return {"path": str(path), "sha256": digest, "bytes": expected_size, "status": "cached"}
    cache = HF_ROOT if any(HF_ROOT.glob("models--*")) else HF_ROOT / "hub"
    path = Path(download(repo_id=repo, filename=filename, revision=revision, cache_dir=str(cache)))
    if path not in snapshots or not verify_asset(path, spec, pinned_snapshot=True):
        raise RuntimeError(f"Pinned asset integrity check failed: {repo}/{filename}")
    return {"path": str(path), "sha256": digest, "bytes": expected_size, "status": "downloaded"}


def parse_references(value: str):
    if value.strip().startswith("["):
        refs = json.loads(value)
    else:
        refs = [value]
    if not isinstance(refs, list) or not 1 <= len(refs) <= 16:
        raise ValueError("references requires 1-16 ordered image paths")
    if not all(isinstance(path, str) and path.strip() for path in refs):
        raise ValueError("Invalid reference image path")
    return [Path(path).expanduser().resolve() for path in refs]


def normalize_pins(pins: str, count: int, frames: int):
    if not pins.strip():
        return ""
    parts = [p.strip().lower() for p in pins.split(",")]
    if len(parts) != count:
        raise ValueError("pins must list one frame index or none per reference image")
    result = []
    seen = set()
    for token in parts:
        if token in ("none", "off", "-", "x"):
            result.append("none")
        else:
            if not re.fullmatch(r"\d+", token):
                raise ValueError("pins must be zero-based frame indices or none")
            pin = int(token)
            if not 0 <= pin < frames or pin in seen:
                raise ValueError("pins must be distinct frame indices within the output")
            seen.add(pin)
            result.append(str(pin))
    return ",".join(result)


def validate_request(mode, prompt, frames, size, seed, pins, count, guide_megapixels):
    assets(mode)
    if not prompt.strip() or not 1 <= count <= 16:
        raise ValueError("Nonempty prompt and at least one reference image are required")
    # Avoid silent upstream rounding (valid frame counts: 17k+5).
    # The initial integration is bounded to the published 226-frame single-pass example.
    if not 5 <= frames <= 226 or (frames - 5) % 17:
        raise ValueError("frames must be 17k+5 between 5 and 226 (e.g. 90 or 226)")
    if not 1 <= seed <= 4294967295:
        raise ValueError("seed must be a positive uint32 for reproducible results")
    dims = re.fullmatch(r"([0-9]+)x([0-9]+)", size)
    mp = re.fullmatch(r"([0-9]+(?:\.[0-9]+)?)mp", size)
    if dims:
        w, h = map(int, dims.groups())
        if not (256 <= w <= 2048 and 256 <= h <= 2048 and w % 32 == 0 and h % 32 == 0 and w * h <= 2_000_000):
            raise ValueError("size requires multiples of 32, between 256-2048 per side, <=2 MP")
    elif not mp or not 0.1 <= float(mp[1]) <= 2.0:
        raise ValueError("size requires WxH or 0.1-2.0mp")
    if guide_megapixels:
        match = re.fullmatch(r"([0-9]+(?:\.[0-9]+)?)mp", guide_megapixels)
        if not match or not 0.1 <= float(match[1]) <= 2.0:
            raise ValueError("guide_megapixels must be empty or 0.1-2.0mp")
    return normalize_pins(pins, count, frames)


def render_command(mode, prompt, frames, size, seed, pins, guide, references, asset_paths, output, prompt_file, guide_megapixels=""):
    pins = validate_request(mode, prompt, frames, size, seed, pins, len(references), guide_megapixels)
    guide_ref = str(guide) + (":" + guide_megapixels if guide_megapixels else "")
    command = [
        "tela", "render", "--preset", "viggle-remake",
        "--checkpoint", str(asset_paths["checkpoint"]), "--text-encoder", str(asset_paths["text"]),
        "--video-vae", str(asset_paths["video_vae"]), "--video-vae-decode", str(asset_paths["video_vae"]),
        "--audio-vae", str(asset_paths["audio_vae"]),
        "--quant", "dit=int8", "--quant", "text=int8", "--quant", "vae-video-dec=int8",
        "--audio", "forced", "--offline", "--preview", "off",
        "--ref", guide_ref,
    ]
    for reference in references:
        command += ["--ref", str(reference)]
    if pins:
        command += ["--pins", pins]
    # Swap schedule belongs to upstream preset. Edit has distinct official knots.
    if mode == "edit":
        command += ["--knots", EDIT_KNOTS]
    command += ["--frames", str(frames), "--size", size, "--seed", str(seed), "--prompt", "@" + str(prompt_file), "-o", str(output)]
    return command


def run_keys(run_id, guide_suffix, reference_suffixes):
    if not re.fullmatch(r"[0-9a-f]{12}", run_id):
        raise ValueError("Invalid run ID")
    if guide_suffix not in VIDEO_SUFFIXES or not 1 <= len(reference_suffixes) <= 16 or any(
        suffix not in IMAGE_SUFFIXES for suffix in reference_suffixes
    ):
        raise ValueError("Invalid guide or reference file suffix")
    root = f"{RUN_ROOT}/{run_id}"
    return f"{root}/guide{guide_suffix}", [f"{root}/ref{i}{suffix}" for i, suffix in enumerate(reference_suffixes)], f"{root}/output.mp4"


def stage_inputs(guide_path, references):
    guide = Path(guide_path).expanduser().resolve()
    refs = parse_references(references)
    if guide.suffix.lower() not in VIDEO_SUFFIXES or any(ref.suffix.lower() not in IMAGE_SUFFIXES for ref in refs):
        raise ValueError("One guide video and ordered raster image reference(s) required")
    total = 0
    for path in [guide, *refs]:
        if not path.is_file() or not path.stat().st_size:
            raise FileNotFoundError(path)
        total += path.stat().st_size
    if total > MAX_INPUT_BYTES:
        raise ValueError("Guide and references exceed 512 MiB combined")
    return guide, refs


def probe_video(path):
    result = subprocess.run(["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(path)],
                            capture_output=True, check=True, timeout=30, text=True)
    streams = json.loads(result.stdout)["streams"]
    video = next((s for s in streams if s.get("codec_type") == "video"), None)
    if not video or not video.get("width") or not video.get("height"):
        raise ValueError("File has no readable video stream")
    return {"width": video["width"], "height": video["height"],
            "frames": video.get("nb_frames"), "audio": sum(s.get("codec_type") == "audio" for s in streams)}


VOLUME = modal.Volume.from_name(VOLUME_NAME, create_if_missing=False, version=2)
IMAGE = (
    modal.Image.from_registry("python:3.12-slim-trixie")
    .apt_install("curl", "ca-certificates", "ffmpeg", "libstdc++6", "libgcc-s1", "libgomp1",
                 "libnuma1", "libatomic1", "libcurl4t64", "libssl3t64", "zlib1g", "libzstd1")
    .pip_install("modal==1.7.1")
    .run_commands(
        "mkdir -p /opt/tela",
        f"curl -fL --retry 5 --retry-delay 2 -o /tmp/tela.tar.gz {TELA_URL}",
        f"echo '{TELA_SHA256}  /tmp/tela.tar.gz' | sha256sum -c -",
        "tar -xzf /tmp/tela.tar.gz -C /opt/tela",
        "TELA_BIN=$(find /opt/tela -type f -name tela | head -1); "
        "test -n \"$TELA_BIN\"; chmod +x \"$TELA_BIN\"; ln -sf \"$TELA_BIN\" /usr/local/bin/tela",
    )
    .env({
        "PATH": "/opt/tela/bin:/usr/local/nvidia/bin:/usr/local/cuda/bin:/usr/local/bin:/usr/bin:/bin",
        "LD_LIBRARY_PATH": "/opt/tela/lib:/opt/tela/lib64:/usr/local/cuda/lib64:/usr/local/nvidia/lib64",
    })
)
PREP_IMAGE = modal.Image.debian_slim(python_version="3.12").pip_install("huggingface_hub>=0.34,<2")
app = modal.App(APP_NAME)


@app.function(image=PREP_IMAGE, volumes={"/volume": VOLUME}, cpu=4, memory=8192, timeout=7200,
              startup_timeout=600, retries=0, max_containers=1, min_containers=0, scaledown_window=10)
def prepare_weights(mode: str):
    from huggingface_hub import hf_hub_download

    manifest = {key: prepare_asset(spec, hf_hub_download) for key, spec in assets(mode).items()}
    VOLUME.commit()
    return manifest


@app.function(image=IMAGE, gpu="RTX-PRO-6000", cpu=8, memory=65536, timeout=1800,
              startup_timeout=900, retries=0, max_containers=1, min_containers=0,
              buffer_containers=0, single_use_containers=True, scaledown_window=10,
              volumes={"/volume": VOLUME})
def render_video(run_id: str, guide_suffix: str, reference_suffixes: list[str], manifest: dict,
                 mode: str, prompt: str, frames: int, size: str, seed: int, pins: str, guide_megapixels: str):
    guide_key, reference_keys, output_key = run_keys(run_id, guide_suffix, reference_suffixes)
    guide = VOLUME_ROOT / guide_key
    refs = [VOLUME_ROOT / key for key in reference_keys]
    target = VOLUME_ROOT / output_key
    if any(not p.is_file() for p in [guide, *refs]):
        raise FileNotFoundError("Uploaded guide/reference missing")
    if sum(p.stat().st_size for p in [guide, *refs]) > MAX_INPUT_BYTES:
        raise ValueError("Input exceeds 512 MiB")
    receipt = target.with_name("receipt.json")
    partial = target.with_name("output.partial.mp4")
    if any(p.exists() for p in (target, receipt, partial)):
        raise FileExistsError(target)
    asset_paths = {}
    for name, spec in assets(mode).items():
        item = manifest[name]
        path = Path(item["path"])
        if item["sha256"] != spec[5]:
            raise RuntimeError(f"Prepared asset digest mismatch: {name}")
        asset_path(path, spec)
        asset_paths[name] = path
    input_probe = probe_video(guide)
    validate_request(mode, prompt, frames, size, seed, pins, len(refs), guide_megapixels)
    env = dict(os.environ, TELA_MODELS=str(MODEL_ROOT), COMFYUI_MODELS=str(MODEL_ROOT),
               HF_HUB_CACHE=str(HF_ROOT / "hub"), HF_HOME=str(HF_ROOT), TELA_OFFLINE="1", HF_HUB_OFFLINE="1")
    gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                                   "--format=csv,noheader"], text=True, timeout=30).strip()
    samples = []
    stop = threading.Event()

    def sample_gpu():
        while not stop.is_set():
            try:
                raw = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used,utilization.gpu",
                                               "--format=csv,noheader,nounits"], text=True, timeout=5)
                samples.extend(tuple(map(int, line.split(","))) for line in raw.splitlines() if line.strip())
            except (OSError, subprocess.SubprocessError, ValueError):
                pass
            stop.wait(0.5)

    thread = threading.Thread(target=sample_gpu, daemon=True)
    log_path = target.with_suffix(".tela.log")
    thread.start()
    started = time.perf_counter()
    try:
        with tempfile.TemporaryDirectory(prefix="viggle-prompt-") as directory:
            prompt_file = Path(directory) / "prompt.txt"
            prompt_file.write_text(prompt, encoding="utf-8")
            command = render_command(mode, prompt, frames, size, seed, pins, guide, refs,
                                     asset_paths, partial, prompt_file, guide_megapixels)
            with log_path.open("w", encoding="utf-8") as log:
                result = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=1650)
        elapsed = time.perf_counter() - started
        if result.returncode != 0 or not partial.is_file() or partial.stat().st_size < 12:
            raise RuntimeError(f"Tela exited {result.returncode}; see {log_path}")
        with partial.open("rb") as stream:
            if stream.read(12)[4:8] != b"ftyp":
                raise RuntimeError("Tela output is not an MP4 container")
        output_probe = probe_video(partial)
        if input_probe["audio"] and not output_probe["audio"]:
            raise RuntimeError("Guide has audio but forced-audio output does not")
        if output_probe["frames"] not in (None, "N/A") and int(output_probe["frames"]) != frames:
            raise RuntimeError("Output frame count does not match request")
        output_bytes, output_hash = partial.stat().st_size, sha256(partial)
        partial.replace(target)
    finally:
        stop.set()
        thread.join(timeout=5)
        partial.unlink(missing_ok=True)
    result = {"backend": "Tela Viggle Remake INT8", "tela_version": TELA_VERSION, "gpu": gpu,
              "mode": mode, "frames": frames, "size": size, "seed": seed, "input_video": input_probe,
              "output_video": output_probe, "render_wall_seconds": round(elapsed, 3),
              "output_key": output_key, "log_key": log_path.relative_to(VOLUME_ROOT).as_posix(),
              "output_bytes": output_bytes, "output_sha256": output_hash,
              "log_bytes": log_path.stat().st_size, "log_sha256": sha256(log_path),
              "peak_gpu_memory_mib": max((x[0] for x in samples), default=None),
              "mean_gpu_utilization_pct": round(sum(x[1] for x in samples) / len(samples), 2) if samples else None,
              "gpu_sample_count": len(samples)}
    # The receipt is the final completion marker, after the validated MP4 and log.
    result["receipt_key"] = receipt.relative_to(VOLUME_ROOT).as_posix()
    receipt_partial = receipt.with_suffix(".json.part")
    try:
        receipt_partial.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        receipt_partial.replace(receipt)
    finally:
        receipt_partial.unlink(missing_ok=True)
    VOLUME.commit()
    return result


@app.local_entrypoint()
def prepare(mode: str = "swap"):
    assets(mode)
    print(json.dumps(prepare_weights.remote(mode), indent=2))


@app.local_entrypoint()
def main(guide_path: str, references: str, prompt: str, mode: str = "swap", frames: int = 90,
         size: str = "0.57mp", seed: int = 104, pins: str = "", guide_megapixels: str = "",
         output_path: str = ""):
    guide, refs = stage_inputs(guide_path, references)
    pins = validate_request(mode, prompt, frames, size, seed, pins, len(refs), guide_megapixels)
    run_id = uuid.uuid4().hex[:12]
    guide_suffix, ref_suffixes = guide.suffix.lower(), [p.suffix.lower() for p in refs]
    guide_key, ref_keys, output_key = run_keys(run_id, guide_suffix, ref_suffixes)
    destination = Path(output_path).expanduser().resolve() if output_path else (
        Path(__file__).resolve().parents[2] / "outputs/viggle-remake-tela" / f"{guide.stem}-{run_id}.mp4"
    )
    log_destination = destination.with_suffix(".tela.log")
    metrics_destination = destination.with_suffix(".metrics.json")
    partial = destination.with_name(f"{destination.name}.{run_id}.part")
    if destination.suffix.lower() != ".mp4" or any(
        p.exists() for p in (destination, log_destination, metrics_destination, partial)
    ):
        raise ValueError("output_path and associated sidecars must be new files")
    destination.parent.mkdir(parents=True, exist_ok=True)
    volume = modal.Volume.from_name(VOLUME_NAME, version=2)
    with volume.batch_upload() as batch:
        batch.put_file(str(guide), guide_key)
        for path, key in zip(refs, ref_keys):
            batch.put_file(str(path), key)
    started = time.perf_counter()
    manifest = prepare_weights.remote(mode)
    prepare_seconds = time.perf_counter() - started
    started = time.perf_counter()
    result = render_video.remote(run_id, guide_suffix, ref_suffixes, manifest, mode, prompt,
                                 frames, size, seed, pins, guide_megapixels)
    remote_receipt = json.loads(b"".join(volume.read_file(result["receipt_key"])))
    if remote_receipt != result:
        raise RuntimeError("Durable render receipt does not match RPC result")
    result.update(run_id=run_id, prepare_wall_seconds=round(prepare_seconds, 3),
                  gpu_call_wall_seconds=round(time.perf_counter() - started, 3), assets=manifest)
    try:
        with partial.open("xb") as stream:
            for chunk in volume.read_file(output_key):
                stream.write(chunk)
        if partial.stat().st_size != result["output_bytes"] or sha256(partial) != result["output_sha256"]:
            raise RuntimeError("Downloaded output integrity check failed")
        if destination.exists():
            raise FileExistsError(destination)
        partial.replace(destination)
    finally:
        partial.unlink(missing_ok=True)
    log_partial = partial.with_suffix(".log.part")
    try:
        with log_partial.open("xb") as stream:
            for chunk in volume.read_file(result["log_key"]):
                stream.write(chunk)
        if log_partial.stat().st_size != result["log_bytes"] or sha256(log_partial) != result["log_sha256"]:
            raise RuntimeError("Downloaded Tela log integrity check failed")
        if log_destination.exists():
            raise FileExistsError(log_destination)
        log_partial.replace(log_destination)
    finally:
        log_partial.unlink(missing_ok=True)
    with metrics_destination.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    print(f"Output: {destination}")
