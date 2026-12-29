"""Serial, private SGLang layer decomposition; preserve ordered RGBA outputs."""
import base64
import hashlib
import io
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import time
from uuid import uuid4

import modal

from runtime.config.model_cache import cache_directory, command_argv, verify_cache
from runtime.config.model_spec import validate
from runtime.serving.image_builder import build_image
from runtime.serving.modal_setup import model_mounts, model_volume
from runtime.serving.process_lifecycle import stop_process, wait_for_health
from runtime.utils.files import atomic_json, atomic_write, read_json

MODEL = "inclusionAI/Ming-Image-0.2-Design-Layer"
MAX_SOURCE = 8 * 1024**2
MAX_LAYER = 16 * 1024**2
MAX_RESPONSE = 128 * 1024**2
MAX_PIXELS = 2048**2
DEFAULT_RESOLUTION = 1024


def png_size(data, *, rgba=False, limit=MAX_SOURCE):
    from PIL import Image
    if not isinstance(data, bytes) or not 0 < len(data) <= limit:
        raise ValueError("PNG byte limit exceeded")
    with Image.open(io.BytesIO(data)) as image:
        if (image.format != "PNG" or (rgba and image.mode != "RGBA")
                or image.width * image.height > MAX_PIXELS):
            raise ValueError("Expected bounded RGBA PNG" if rgba else "Expected bounded PNG")
        size = image.size
        image.load()
        return size


def source_size(data):
    width, height = png_size(data)
    if width * 4 < height or height * 4 < width:
        raise ValueError("Ming input aspect ratio must be between 1:4 and 4:1")
    return width, height


def validate_output_canvas(source, output, resolution):
    # Native SGLang selects the closest official aspect bucket and restores the
    # input aspect ratio; allow integer rounding in either output dimension.
    sw, sh = source
    ow, oh = output
    if sw == sh and (ow, oh) != (resolution, resolution):
        raise ValueError("Square Ming output must match the requested working resolution")
    if abs(ow * sh - oh * sw) > sw + sh:
        raise ValueError("Ming returned a distorted reference aspect ratio")


def request_fields(prompt, layers, resolution, seed):
    if type(layers) is not int or not 1 <= layers <= 16:
        raise ValueError("layers must be 1..16")
    if type(resolution) is not int or resolution not in (512, 1024):
        raise ValueError("resolution must be 512 or 1024")
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("Invalid seed")
    if not isinstance(prompt, str) or len(prompt.encode("utf-8")) > 32768:
        raise ValueError("Prompt must be <=32 KiB")
    counts = [int(a or b) for a, b in re.findall(
        r"(?:into\s+(\d+)\s+layers?\b|number of layers:\s*(\d+))", prompt, re.I)]
    if any(count != layers for count in counts):
        raise ValueError("Prompt layer count disagrees with explicit layers")
    if not counts:
        prompt = f"Decompose this image into {layers} layers.\n{prompt}".strip()
    # A square size is the *working bucket*, not a stretch/crop request.
    # SGLang Ming restores non-square input aspect from its native table.
    return {"prompt": prompt, "num_layers": str(layers), "size": f"{resolution}x{resolution}",
            "num_inference_steps": "12", "seed": str(seed), "n": "1",
            "output_format": "png", "response_format": "b64_json"}


def decode_layers(body, expected):
    data = body.get("data") if isinstance(body, dict) else None
    if not isinstance(data, list) or len(data) != expected:
        raise ValueError("Layer response must contain exactly the requested ordered entries")
    result, expected_size = [], None
    for item in data:
        encoded = item.get("b64_json") if isinstance(item, dict) else None
        if not isinstance(encoded, str) or len(encoded) > 4 * ((MAX_LAYER + 2) // 3):
            raise ValueError("Invalid layer payload")
        content = base64.b64decode(encoded, validate=True)
        size = png_size(content, rgba=True, limit=MAX_LAYER)
        if expected_size is not None and size != expected_size:
            raise ValueError("Layer canvases disagree")
        expected_size = size
        result.append((content, size))
    return result


def decompose_http(port, source, fields, *, timeout, client=None):
    """Use upstream's multipart edits API; do not discard the second layer onward."""
    import httpx
    if client is None:
        with httpx.Client(trust_env=False, follow_redirects=False, timeout=timeout) as owned:
            return decompose_http(port, source, fields, timeout=timeout, client=owned)
    payload = bytearray()
    with client.stream("POST", f"http://127.0.0.1:{port}/v1/images/edits",
                       data=fields, files={"image": ("input.png", source, "image/png")},
                       timeout=timeout) as response:
        response.raise_for_status()
        for chunk in response.iter_bytes():
            if len(payload) + len(chunk) > MAX_RESPONSE:
                raise ValueError("Layer response exceeds byte limit")
            payload.extend(chunk)
    return decode_layers(json.loads(payload), int(fields["num_layers"]))


def store_layers(directory, layers, *, receipt):
    """No composite frame is inserted. The manifest is published last."""
    path = Path(directory)
    path.mkdir(parents=True, exist_ok=False)
    entries = []
    for index, (content, size) in enumerate(layers, 1):
        name = f"layer_{index:02d}.png"
        atomic_write(path / name, content)
        entries.append({"name": name, "order": index, "bytes": len(content),
                        "sha256": hashlib.sha256(content).hexdigest(),
                        "width": size[0], "height": size[1], "mode": "RGBA"})
    manifest = {**receipt, "order": "front-to-back", "layers": entries}
    atomic_json(path / "manifest.json", manifest)
    return manifest


def kernel_cache_env(spec, identity, recipe):
    """Reuse executable caches only for the same pinned wheel recipe and hardware."""
    from runtime.engines.sglang import kernel_cache_namespace
    namespace = kernel_cache_namespace({**identity, "deployment_version": recipe})
    if not namespace:
        return {}
    root = cache_directory(spec) + "/engine-cache/" + namespace
    return {
        "SGLANG_CACHE_DIR": root + "/sglang",
        "SGLANG_JIT_CACHE_DIR": root + "/sglang/jit",
        "TRITON_CACHE_DIR": root + "/triton",
        "TORCHINDUCTOR_CACHE_DIR": root + "/inductor",
        "CUDA_CACHE_PATH": root + "/cuda",
        "FLASHINFER_WORKSPACE_BASE": root + "/flashinfer",
    }


class MingLayer:
    @modal.enter()
    def start(self):
        self.initialize()

    def initialize(self):
        # A failed Modal @enter can be rescheduled independently of function retries.
        # Keep the failure on this worker and report it through the actual method.
        self.process = None
        self.model_view = None
        self.start_error = None
        try:
            self._start_engine()
        except Exception as exc:
            self.start_error = f"{type(exc).__name__}: {exc}"
            self._stop_engine()
            print(json.dumps({"event": "ming_layer_start_failed", "error": self.start_error}), flush=True)

    def _start_engine(self):
        self.spec = validate(read_json(Path("/opt/model.candidate.json")))
        self.volume = model_volume()
        # Query without initializing CUDA in the Python parent process.
        gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.total",
                                       "--format=csv,noheader,nounits"], text=True, timeout=10).strip().splitlines()
        if len(gpu) != 1 or "RTX PRO 6000" not in gpu[0] or int(gpu[0].rsplit(",", 1)[1]) < 90 * 1024:
            raise RuntimeError("This candidate requires one 96GB RTX PRO 6000")
        self.gpu = gpu[0]
        paths, self.cache_fingerprint = verify_cache(self.spec, phase="engine_start")
        self.model_view = tempfile.TemporaryDirectory(prefix="ming-layer-")
        named_path = Path(self.model_view.name) / "Ming-Image-0.2-Design-Layer"
        # SGLang identifies Ming checkpoint variants by this name, not HF snapshot hash.
        named_path.symlink_to(paths["model"].resolve(), target_is_directory=True)
        from runtime.telemetry.sampler import ResourceMonitor
        self.resources = ResourceMonitor(interval=2)
        self.resources.start()
        started = time.perf_counter()
        try:
            argv = command_argv(self.spec, {**paths, "model": named_path})
            from runtime.serving.model_runtime import snapshot_environment
            # Modal injects its SDK on workers without installed distribution metadata.
            # Resolve the recipe on the local client; no identity means no persistent cache.
            recipe = os.environ.get("MING_LAYER_RECIPE_ID", "")
            cache_env = kernel_cache_env(self.spec, snapshot_environment(self.spec), recipe) if re.fullmatch(r"[a-f0-9]{64}", recipe) else {}
            try:
                for directory in set(cache_env.values()):
                    Path(directory).mkdir(parents=True, exist_ok=True)
            except OSError:
                cache_env = {}
            print(json.dumps({"event": "ming_layer_kernel_cache", "path": cache_env.get("SGLANG_CACHE_DIR")}), flush=True)
            self.process = subprocess.Popen(argv, env={**os.environ, **cache_env})
            wait_for_health(self.process, f"http://127.0.0.1:{self.spec['port']}/health",
                            timeout=self.spec["startup_timeout"] - 60)
            if cache_env:
                from runtime.serving.llm_runtime import commit_engine_cache
                commit_engine_cache(self.volume, self.spec["service"])
        except BaseException:
            self._stop_engine()
            raise
        self.startup_seconds = time.perf_counter() - started

    @modal.method()
    def decompose(self, image: bytes, prompt: str = "", layers: int = 2,
                  resolution: int = DEFAULT_RESOLUTION, seed: int = 42):
        if self.start_error:
            raise RuntimeError(f"Ming layer startup failed: {self.start_error}")
        input_size = source_size(image)
        fields = request_fields(prompt, layers, resolution, seed)
        started = time.perf_counter()
        results = decompose_http(self.spec["port"], image, fields, timeout=self.spec["timeout"] - 60)
        seconds = time.perf_counter() - started
        for _, dimensions in results:
            validate_output_canvas(input_size, dimensions, resolution)
        relative = "/model-results/ming-design-layer/" + uuid4().hex
        manifest = store_layers("/data" + relative, results, receipt={
            "model": self.spec["model"], "revision": self.spec["revision"],
            "cache_fingerprint": self.cache_fingerprint, "gpu": self.gpu,
            "engine": "sglang-1.0.1", "resolution": resolution, "seed": seed,
            "source_width": input_size[0], "source_height": input_size[1],
            "source_sha256": hashlib.sha256(image).hexdigest(), "startup_seconds": self.startup_seconds,
            "inference_seconds": seconds, "path": relative,
            "container_id": os.environ.get("MODAL_TASK_ID"),
            "resources": self.resources.snapshot()})
        self.volume.commit()
        return manifest

    @modal.exit()
    def stop(self):
        self._stop_engine()

    def _stop_engine(self):
        if self.process is not None:
            stop_process(self.process)
            self.process = None
        if self.model_view is not None:
            self.model_view.cleanup()
            self.model_view = None
        if getattr(self, "resources", None) is not None and self.resources.thread.is_alive():
            self.resources.stop()


def create_app(config_path):
    path = Path(config_path)
    spec = validate(read_json(path))
    if (spec["model"] != MODEL or spec["operation"] != "decompose"
            or spec["gpu"] != "RTX-PRO-6000" or spec["max_containers"] != 1
            or spec["memory_snapshot"] != "off"):
        raise ValueError("Unexpected Ming layer candidate")
    app = modal.App(spec["app_name"])
    from runtime.serving.versioned_image import recipe_identity
    image_spec = {**spec, "env": {**spec.get("env", {}), "MING_LAYER_RECIPE_ID": recipe_identity(spec)}}
    image = build_image(image_spec, offline=True).add_local_file(
        str(path), "/opt/model.candidate.json", copy=False)
    handle = app.cls(image=image, serialized=False, gpu=spec["gpu"], cpu=spec["cpu"],
                     memory=spec["memory"], volumes=model_mounts(spec), min_containers=0,
                     max_containers=1, buffer_containers=0, retries=0,
                     scaledown_window=spec["scaledown_window"], timeout=spec["timeout"],
                     startup_timeout=spec["startup_timeout"])(MingLayer)
    return app, handle
