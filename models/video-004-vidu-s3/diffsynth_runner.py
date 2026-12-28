"""Pinned DiffSynth-Studio Avatar Pro acceptance, sharing Vidu 028 caches."""
import hashlib
import json
import os
from pathlib import Path
import tempfile
import threading
import time
import wave

from benchmark import (avatar_fixture, container_memory_peak, gpu_sample, inspect_video,
                       verified_paths)
from diffsynth_prepare import CACHE, validate_manifest
from runtime.utils.files import atomic_json, read_json

SOURCE = "7e0e5171c47404a6d1fc26f994253f7bd1adf2f3"
EXPECTED = {
    "backbone": "e66d5d697e828395c40026252a3b8c2c",
    "refiner": "76a28fceeeec3252059f19de8889e836",
    "lightvae": "0313d023fe9ef51ccd13b3dcc0c9b860",
    "audio_vae": "e1511cc8233cae74a92fbdff2b722ef7",
    "text_encoder": "b10a98b8d657d284067e499dc6d306f2",
    "wav2vec": "1f6d512b1bdea8940c4536502757c705",
    "wan_vae": "e1de6c02cdac79f8b739f4d3698cd216",
}
PROMPTS = ["Look directly at the camera and speak naturally with a friendly expression.",
           "Continue speaking, smile gently and nod slightly while looking at the camera."]
RANGES = [[0, 1.5], [1.5, 3]]


def verify_text_encoder_backend():
    import copy
    import inspect
    import torch
    from diffsynth.models.vidu_s3_text_encoder import ViduS3TextEncoder
    from transformers.models.t5gemma.modeling_t5gemma import T5GemmaEncoderModel

    # Verify the imported bytecode, not only the text file on disk: uv may
    # have precompiled unchecked-hash .pyc before the image patch.
    constants = ViduS3TextEncoder.__init__.__code__.co_consts
    if "eager" not in constants or "sdpa" in constants:
        raise RuntimeError(f"Pinned text encoder eager source not active: {inspect.getfile(ViduS3TextEncoder)}")
    # The real full-size wrapper is instantiated on meta, not allocated.
    with torch.device("meta"):
        encoder = ViduS3TextEncoder()
    if (encoder.model.config._attn_implementation != "eager"
            or encoder.model.config.encoder._attn_implementation != "eager"):
        raise RuntimeError("Pinned eager compatibility patch missing")
    config = encoder.model.config
    unsupported = copy.deepcopy(config)
    unsupported._attn_implementation = "sdpa"
    try:
        with torch.device("meta"):
            T5GemmaEncoderModel(unsupported)
    except ValueError as exc:
        if "scaled_dot_product_attention" not in str(exc):
            raise
    else:
        raise RuntimeError("Expected upstream SDPA incompatibility not reproduced")
    # Real CPU forward, using a deliberately tiny eager T5Gemma configuration.
    tiny = copy.deepcopy(config)
    for key, value in {"hidden_size": 64, "intermediate_size": 128,
                       "num_attention_heads": 2, "num_key_value_heads": 1,
                       "head_dim": 32, "num_hidden_layers": 2,
                       "layer_types": ["sliding_attention", "full_attention"],
                       "max_position_embeddings": 128, "sliding_window": 32,
                       "query_pre_attn_scalar": 32, "vocab_size": 128}.items():
        setattr(tiny.encoder, key, value)
    tiny._attn_implementation = "eager"
    with torch.device("cpu"), torch.no_grad():
        model = T5GemmaEncoderModel(tiny).float().eval()
        inputs = torch.tensor([[2, 3, 4]])
        output = model(input_ids=inputs, attention_mask=torch.ones_like(inputs)).last_hidden_state
    if tuple(output.shape) != (1, 3, 64) or not torch.isfinite(output).all():
        raise RuntimeError("Tiny CPU eager forward failed")
    return {"text_encoder_backend": "eager", "sdpa_supported": bool(T5GemmaEncoderModel._supports_sdpa),
            "constructor_signature": str(inspect.signature(T5GemmaEncoderModel.__init__)),
            "full_meta_constructor": True, "nested_backend": "eager", "tiny_forward_shape": list(output.shape)}


def environment_remote():
    import importlib.metadata as md
    import torch
    import triton
    import torchaudio
    import av
    from diffsynth.pipelines.vidu_s3 import ViduS3AvatarPipeline, ModelConfig
    from diffsynth.core.attention import list_attention_implementations
    from diffsynth.utils.data.audio_video import write_video_audio
    if "torch" not in list_attention_implementations():
        raise RuntimeError("Torch SDPA backend unavailable")
    versions = {name: md.version(name) for name in ("diffsynth", "torch", "triton", "torchvision",
                                                      "torchaudio", "transformers", "av", "entropack")}
    direct = json.loads(md.distribution("diffsynth").read_text("direct_url.json"))
    if direct.get("vcs_info", {}).get("commit_id") != SOURCE:
        raise RuntimeError("Installed DiffSynth source commit mismatch")
    if versions["torch"] != "2.14.0+cu130" or versions["triton"] != "3.8.0":
        raise RuntimeError("Unexpected pinned engine dependency versions")
    return {"status": "passed", "versions": versions, "source": SOURCE, "cuda": torch.version.cuda,
            "attention": "torch", "gpu": False, **verify_text_encoder_backend()}


def model_paths(manifest, *, common_only=False):
    from runtime.config.model_spec import validate
    config = validate(read_json("/opt/model.candidate.json"))
    paths, existing_fp = verified_paths(config, phase="diffsynth_cache")
    models = {
        "refiner": sorted(str(f) for f in (paths["model"] / "refiner/avatar/quantized").glob("model-*.safetensors")),
        "lightvae": str(paths["common_model"] / "lightvae/decoder.safetensors"),
        "audio_vae": str(paths["model"] / "audio_vae/model.safetensors"),
        "text_encoder": sorted(str(f) for f in paths["text_encoder"].glob("model-*.safetensors")),
        "wav2vec": str(paths["wav2vec"] / "model.safetensors"),
        "wan_vae": str(paths["video_vae"] / "Wan2.2_VAE.pth"),
    }
    if not models["refiner"] or not models["text_encoder"]:
        raise RuntimeError("Missing shared model shards")
    fp = existing_fp
    if not common_only:
        marker = Path(CACHE) / "ready.json"
        if not marker.is_file() or read_json(marker) != manifest:
            raise RuntimeError("Repackage not published by CPU preparation")
        shards = []
        for item in validate_manifest(manifest):
            file = Path(CACHE) / item["path"]
            if file.stat().st_size != item["size"]:
                raise RuntimeError("Repackage incomplete")
            shards.append(str(file))
        models["backbone"] = shards
        fp = hashlib.sha256(json.dumps({"common": existing_fp, "repackage": manifest},
                                       sort_keys=True).encode()).hexdigest()
    original = sorted(str(f) for f in (paths["model"] / "avatar-pro/backbone/quantized").glob("model-*.safetensors"))
    return models, str(paths["text_encoder"]), fp, original


def preflight_remote(manifest, portrait, speech, common_only=False):
    from diffsynth.core.loader.file import hash_model_file
    from diffsynth.pipelines.vidu_s3 import ModelConfig
    result = environment_remote()
    models, tokenizer, fp, original = model_paths(manifest, common_only=common_only)
    model_hashes = {}
    for name, path in models.items():
        digest = hash_model_file(path)
        if digest != EXPECTED[name]:
            raise RuntimeError(f"{name} model key/shape hash {digest} does not match DiffSynth {EXPECTED[name]}")
        model_hashes[name] = digest
    if not Path(tokenizer, "config.json").is_file():
        raise RuntimeError("Missing cached T5 tokenizer")
    with tempfile.TemporaryDirectory() as temp:
        media = avatar_fixture(Path(temp), portrait, speech)
    return {**result, "status": "common-only" if common_only else "passed",
            "fingerprint": fp, "models": model_hashes, "media": media,
            "original_backbone_key_shape_hash": hash_model_file(original)}


def render_remote(run_id, manifest, expected_fp, portrait, speech):
    import modal
    import torch
    from PIL import Image
    from diffsynth.pipelines.vidu_s3 import ViduS3AvatarPipeline, ModelConfig
    from diffsynth.utils.data.audio_video import write_video_audio
    from runtime.utils.outputs import validate_path_component

    started = time.perf_counter()
    validate_path_component(run_id)
    gpu = gpu_sample()
    models, tokenizer, fp, _ = model_paths(manifest)
    if fp != expected_fp:
        raise RuntimeError("Repackage/common fingerprint differs from CPU gate")
    target = Path("/data/model-results/vidu-s3") / run_id
    target.mkdir(parents=True, exist_ok=False)
    media = avatar_fixture(target, portrait, speech)
    stop = threading.Event()
    samples = [gpu["used_mib"]]
    def sample():
        while not stop.wait(1):
            try:
                samples.append(gpu_sample()["used_mib"])
            except Exception:
                break
    monitor = threading.Thread(target=sample, daemon=True)
    monitor.start()
    torch.cuda.reset_peak_memory_stats()
    try:
        # Exactly the upstream W4A8 CPU-offload/prefetch configuration.
        # B200 SM100 is not supported by their SageAttention8bit backend,
        # so use its registered native torch SDPA backend instead.
        vram = {"offload_dtype": torch.bfloat16, "offload_device": "cpu",
                "onload_dtype": torch.bfloat16, "onload_device": "cpu",
                "preparing_dtype": torch.bfloat16, "preparing_device": "cuda",
                "computation_dtype": torch.bfloat16, "computation_device": "cuda",
                "pin_memory": True}
        configs = [ModelConfig(path=models[name], **vram)
                   for name in ("backbone", "refiner", "lightvae")]
        configs += [ModelConfig(path=models["audio_vae"], computation_dtype=torch.float32),
                    ModelConfig(path=models["text_encoder"], **vram),
                    ModelConfig(path=models["wav2vec"]),
                    ModelConfig(path=models["wan_vae"], **vram)]
        load_start = time.perf_counter()
        print("DIFFSYNTH_LOADING", flush=True)
        pipe = ViduS3AvatarPipeline.from_pretrained(torch_dtype=torch.bfloat16, device="cuda",
                vram_limit=torch.cuda.mem_get_info()[1] / (1024**3) - 20,
                model_configs=configs, tokenizer_config=ModelConfig(path=tokenizer, **vram))
        torch.cuda.synchronize()
        load_s = time.perf_counter() - load_start
        print("DIFFSYNTH_READY", json.dumps({"elapsed_s": load_s}), flush=True)
        with wave.open(str(target / "speech.wav"), "rb") as audio:
            samples_pcm = torch.frombuffer(bytearray(audio.readframes(audio.getnframes())), dtype=torch.int16)
        # Convert the same 48 kHz PCM16 input to stereo as upstream does.
        audio = samples_pcm.float().div(32768).view(1, 1, -1).repeat(1, 2, 1)
        frame = Image.open(target / "portrait.png").convert("RGB")
        generation_start = time.perf_counter()
        frames = pipe(prompts=PROMPTS, time_ranges=RANGES, first_frame=frame,
                      height=592, width=448, audio=audio, duration=3, seed=42)
        torch.cuda.synchronize()
        generation_s = time.perf_counter() - generation_start
        if len(frames) != 73:
            raise RuntimeError(f"Expected 73 output frames, received {len(frames)}")
        mux_audio = torch.cat([torch.zeros(1, 2, 2000), audio], dim=-1)[..., :len(frames)*2000]
        mux_started = time.perf_counter()
        destination = target / "video.mp4"
        write_video_audio(frames, mux_audio[0], str(destination), fps=24, audio_sample_rate=48000)
        mux_s = time.perf_counter() - mux_started
        details = inspect_video(destination, avatar=True)
        if (details["width"], details["height"]) != (896, 1184):
            raise RuntimeError("Output does not match SGLang comparison canvas")
        receipt = {"status": "passed", "source": SOURCE, "run_id": run_id, "fingerprint": fp,
                   "load_s": load_s, "generation_s": generation_s, "mux_s": mux_s,
                   "remote_wall_s": time.perf_counter() - started, "gpu": gpu,
                   "peak_vram_mib": max(samples), "gpu_samples": len(samples),
                   "torch_peak_allocated_mib": torch.cuda.max_memory_allocated()/1024**2,
                   "torch_peak_reserved_mib": torch.cuda.max_memory_reserved()/1024**2,
                   "cgroup_memory_peak_bytes": container_memory_peak(), "media": media,
                   "video": details, "video_bytes": destination.stat().st_size,
                   "video_sha256": hashlib.sha256(destination.read_bytes()).hexdigest(),
                   "prompts": PROMPTS, "time_ranges": RANGES, "seed": 42, "attention": "torch"}
        atomic_json(target / "receipt.json", receipt)
        modal.Volume.from_name("model-store", create_if_missing=False).commit()
        print("DIFFSYNTH_RESULT", json.dumps(receipt), flush=True)
        return receipt
    except Exception as exc:
        partial = {"status": "failed", "error_type": type(exc).__name__, "error": str(exc),
                   "gpu": gpu, "peak_vram_mib": max(samples), "gpu_samples": len(samples),
                   "remote_wall_s": time.perf_counter() - started}
        try:
            output = target / "video.mp4"
            if output.is_file():
                partial.update(unvalidated_video_bytes=output.stat().st_size,
                               unvalidated_video_sha256=hashlib.sha256(output.read_bytes()).hexdigest())
            atomic_json(target / "failed-receipt.json", partial)
            modal.Volume.from_name("model-store", create_if_missing=False).commit()
        except Exception:
            pass
        print("DIFFSYNTH_FAILED", json.dumps(partial), flush=True)
        raise
    finally:
        stop.set()
        monitor.join(timeout=16)
