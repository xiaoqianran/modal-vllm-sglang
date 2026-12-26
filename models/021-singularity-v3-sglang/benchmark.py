"""Bounded opt-in Singularity V3 SGLang benchmark; no network or model load on import."""
from hashlib import sha256
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
import time

from runtime.config.model_cache import command_argv
from runtime.config.model_spec import parameters, validate
from runtime.serving.inference_api import SGLangVideoClient
from runtime.serving.process_lifecycle import stop_process, wait_for_health
from runtime.utils.files import atomic_write, read_json
from runtime.utils.media import image_format, MAX_FRAME

CHECKPOINT = "Minimax-h3_Singularity_ref2va_v3_int8.safetensors"
WEIGHT_SHA256 = "ad57a3e799d568194193c5035a0f947140b2630f0ed9125465d0b95338527c48"
WEIGHT_BYTES = 34_004_507_622
REVISION = "6a071b1cab44c5ace5b611644673683005d42653"
BASE_REVISION = "12253298adb81e36757eabebb81d2ba1c0cc70cc"
FIXTURE_SHA256 = "051a3a4e6a38c8e5c054c972abac653f95199bb0d77c94279ea14fa23719aecd"


def spec(path=None):
    return validate(read_json(path or Path(__file__).with_name("model.candidate.json")))


def require_region(region):
    if region not in {"ap-southeast", "jp"}:
        raise ValueError("Use an explicitly eligible Modal region: ap-southeast or jp")
    return region


def reference_payload(config, prompt, reference, *, seed=42):
    """Direct native engine Ref2VA, not the production gateway's FL2VA keyframe transport."""
    if not isinstance(prompt, str) or not prompt.strip() or "<Picture 1>" not in prompt:
        raise ValueError("Reference prompt must identify <Picture 1>")
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("seed must be a uint32")
    reference = Path(reference)
    if (not reference.is_absolute() or not reference.is_file() or reference.is_symlink()
            or not 0 < reference.stat().st_size <= MAX_FRAME):
        raise ValueError("Reference must be a bounded absolute local image file")
    blob = reference.read_bytes()
    image_format(blob)
    if sha256(blob).hexdigest() != FIXTURE_SHA256:
        raise ValueError("Reference does not match shared benchmark fixture")
    payload = parameters(config, {}, "ref2va")
    payload.update(prompt=prompt, seed=seed, conditions=[
        {"type": "image", "uri": reference.as_uri(), "role": "reference"}
    ])
    return payload


def verify_checkpoint(path):
    """Confirm the exact checkpoint (not the pruned variant) before starting the engine."""
    path = Path(path)
    if path.name != CHECKPOINT or not path.is_file() or path.stat().st_size != WEIGHT_BYTES:
        raise ValueError("Wrong or incomplete Singularity V3 INT8 checkpoint")
    # This verification is explicitly timed separately from engine startup.
    with path.open("rb") as stream:
        import hashlib
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != WEIGHT_SHA256:
        raise ValueError("Singularity V3 weight SHA256 mismatch")
    return digest


def native_model_view(source, destination):
    """Local root for SGLang registry and hybrid variant selection.

    The official repository's root index uses Diffusers modular triples, which
    the pinned SGLang local registry rejects before resolving --model-variant.
    Use the exact native Ref2VA index at both root and partition; symlink only
    the real prepared support components, copy metadata, never the weights.
    """
    source, destination = Path(source).resolve(), Path(destination)
    partition = source / "Ref2VA"
    native_index = partition / "model_index.json"
    index = read_json(native_index)
    components = {"text_encoder", "tokenizer", "video_vae", "audio_vae", "transformer", "processor"}
    declared = {name for name, value in index.items()
                if not name.startswith("_") and isinstance(value, list)
                and len(value) == 2 and all(isinstance(item, str) for item in value)}
    if (index.get("_class_name") != "MiniMaxH3Pipeline"
            or index.get("_minimax_h3", {}).get("partition") != "ref2va"
            or declared != components):
        raise ValueError("Unexpected native MiniMax H3 Ref2VA model index")
    for name in components:
        path = partition / name
        if not path.is_dir() or not path.resolve().is_relative_to(partition.resolve()):
            raise ValueError(f"Missing or escaping native component: {name}")
    dit_config = partition / "transformer" / "config.json"
    if not dit_config.is_file():
        raise ValueError("Missing native transformer config")
    destination.mkdir(exist_ok=False)
    local_partition = destination / "Ref2VA"
    local_partition.mkdir()
    for directory in (destination, local_partition):
        atomic_write(directory / "model_index.json", native_index.read_bytes())
    for name in sorted(components):
        local = local_partition / name
        if name == "transformer":
            # Keep the base config local as SGLang may infer quantized metadata.
            # The explicitly selected full-INT8 transformer file stays shared.
            local.mkdir()
            atomic_write(local / "config.json", dit_config.read_bytes())
        else:
            local.symlink_to((partition / name).resolve(), target_is_directory=True)
        (destination / name).symlink_to(local, target_is_directory=True)
    return destination


def probe_media(path):
    raw = subprocess.check_output(["ffprobe", "-v", "error", "-count_frames",
        "-show_streams", "-show_format", "-of", "json", str(path)], text=True, timeout=90)
    info = json.loads(raw)
    videos = [s for s in info["streams"] if s["codec_type"] == "video"]
    audios = [s for s in info["streams"] if s["codec_type"] == "audio"]
    if len(videos) != 1 or len(audios) != 1:
        raise ValueError("Expected exactly one audio and one video stream")
    video, audio = videos[0], audios[0]
    if (video["width"], video["height"]) != (864, 480) or video["codec_name"] != "h264":
        raise ValueError("Unexpected output canvas or codec")
    duration = float(info["format"]["duration"])
    if not 4.8 <= duration <= 5.3:
        raise ValueError("Video duration outside benchmark tolerance")
    return {"width": video["width"], "height": video["height"],
            "frames": int(video["nb_read_frames"]), "fps": video["r_frame_rate"],
            "duration": duration, "video_codec": video["codec_name"],
            "audio_codec": audio["codec_name"], "audio_rate": int(audio["sample_rate"]),
            "audio_channels": audio["channels"]}


def run(config, paths, prompt, reference, output):
    """Start one local server, submit one job only, and reap process on all outcomes."""
    reference = Path(reference)
    output = Path(output)
    if output.exists():
        raise FileExistsError("Refusing to overwrite benchmark output")
    payload = reference_payload(config, prompt, reference)
    started = time.perf_counter()
    weight_digest = verify_checkpoint(paths["singularity"] / CHECKPOINT)
    weight_check_seconds = time.perf_counter() - started
    with TemporaryDirectory(prefix="sv3-sglang-view-") as directory:
        view = native_model_view(paths["model"], Path(directory) / "MiniMax-H3")
        return _run_engine(config, {**paths, "model": view}, prompt, payload, output,
                           weight_digest, weight_check_seconds)


def _run_engine(config, paths, prompt, payload, output, weight_digest, weight_check_seconds):
    argv = command_argv(config, paths)
    endpoint = f"http://127.0.0.1:{config['port']}"
    started = time.perf_counter()
    process = subprocess.Popen(argv)
    try:
        wait_for_health(process, endpoint + "/health", timeout=config["startup_timeout"])
        # Existing SGLang video API client; no middleware or model-specific HTTP proxy.
        startup = time.perf_counter() - started
        client = SGLangVideoClient(endpoint)
        began = time.perf_counter()
        job_id = client.submit(payload, timeout=120)
        state = client.wait(job_id, timeout=700, poll=2, max_poll=4, status_timeout=15, attempts=1)
        generation = time.perf_counter() - began
        transfer = time.perf_counter()
        blob = client.content(job_id, timeout=60, attempts=1)
        transfer_seconds = time.perf_counter() - transfer
        atomic_write(output, blob)
        media = probe_media(output)
        return {"backend": "sglang", "weight_sha256": weight_digest,
                "weight_check_seconds": weight_check_seconds, "startup_seconds": startup,
                "generation_seconds": generation, "download_seconds": transfer_seconds,
                "job_id": job_id, "engine_state": state, "media": media,
                "video_bytes": len(blob), "video_sha256": sha256(blob).hexdigest(),
                "reference_sha256": FIXTURE_SHA256, "params": {
                  key: value for key, value in payload.items() if key != "conditions"
                }}
    finally:
        stop_process(process)


def render_remote(prompt: str, reference_png: bytes, run_id: str, region: str):
    from pathlib import Path
    from runtime.config.model_cache import verify_cache
    from runtime.serving.modal_setup import model_volume
    from runtime.utils.files import atomic_json
    from runtime.utils.outputs import validate_path_component
    import tempfile
    import time
    from runtime.telemetry.sampler import ResourceMonitor
    validate_path_component(run_id)
    started = time.perf_counter()
    config = spec(Path("/opt/model.candidate.json"))
    paths, fingerprint = verify_cache(config, phase="candidate_gpu_start")
    destination = Path("/data/model-results/singularity-v3-sglang") / run_id
    destination.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory() as directory:
        source = Path(directory) / "reference.png"
        source.write_bytes(reference_png)
        monitor = ResourceMonitor(interval=2)
        monitor.start()
        try:
            receipt = run(config, paths, prompt, source, destination / "video.mp4")
            receipt["resources"] = monitor.snapshot()
        finally:
            monitor.stop()
    receipt.update(cache_fingerprint=fingerprint, region_requested=region,
                   region_reported=__import__("os").getenv("MODAL_REGION"), gpu_function_seconds=time.perf_counter()-started)
    atomic_json(destination / "receipt.json", receipt)
    model_volume().commit()
    return receipt
