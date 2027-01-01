"""Private, serial native inference. CPU preparation owns all network access."""
import importlib.util
import io
from pathlib import Path
import wave

import modal

from runtime.config.model_cache import verify_cache
from runtime.config.model_spec import validate
from runtime.serving.image_builder import build_image
from runtime.serving.modal_setup import model_mounts
from runtime.utils.files import read_json


def encode_pcm(samples, rate, *, expected_rate):
    import numpy as np

    value = np.asarray(samples)
    if value.ndim == 1:
        value = value[:, None]
    if (type(rate) is not int or rate != expected_rate or value.ndim != 2
            or not 1 <= value.shape[1] <= 2 or not 0 < value.shape[0] <= rate * 120
            or not np.issubdtype(value.dtype, np.floating) or not np.isfinite(value).all()):
        raise ValueError("Invalid native audio output")
    pcm = np.rint(np.clip(value, -1, 1) * 32767).astype("<i2")
    if not pcm.any():
        raise ValueError("Native engine returned silent audio")
    stream = io.BytesIO()
    with wave.open(stream, "wb") as output:
        output.setparams((value.shape[1], 2, rate, 0, "NONE", "not compressed"))
        output.writeframes(pcm.tobytes())
    return stream.getvalue()


class NativeAudio:
    @modal.enter()
    def start(self):
        spec = validate(read_json(Path("/opt/model.json")))
        paths, self.fingerprint = verify_cache(spec, phase="engine_start")
        module = importlib.util.spec_from_file_location("native_adapter", "/opt/native_adapter.py")
        self.adapter = importlib.util.module_from_spec(module)
        module.loader.exec_module(self.adapter)
        self.engine = self.adapter.load(paths)
        self.revision = spec["revision"]

    @modal.method()
    def generate(self, **request) -> dict:
        samples, rate = self.adapter.infer(self.engine, **request)
        return {"wav": encode_pcm(samples, rate, expected_rate=self.adapter.SAMPLE_RATE),
                "sample_rate": rate, "revision": self.revision,
                "cache_fingerprint": self.fingerprint}


def create_app(config_path):
    path = Path(config_path)
    spec = validate(read_json(path))
    if spec["kind"] not in {"foley", "tts"}:
        raise ValueError("Expected native audio manifest")
    app = modal.App(spec["app_name"])
    image = (build_image(spec, offline=True)
             .add_local_file(str(path), "/opt/model.json", copy=False)
             .add_local_file(str(path.with_name("adapter.py")), "/opt/native_adapter.py", copy=False))
    # HunyuanVideo-Foley has territorial exclusions; widen only to the permitted US pool.
    resources = {} if spec["kind"] == "tts" else {"gpu": spec["gpu"], "region": "us"}
    handle = app.cls(image=image, serialized=False, cpu=spec["cpu"], memory=spec["memory"],
                     volumes=model_mounts(spec), min_containers=0, max_containers=1,
                     scaledown_window=spec["scaledown_window"], timeout=spec["timeout"],
                     startup_timeout=spec["startup_timeout"], **resources)(NativeAudio)
    return app, handle
