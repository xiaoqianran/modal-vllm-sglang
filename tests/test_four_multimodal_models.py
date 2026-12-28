import importlib
import json
import io
from pathlib import Path
import warnings
import wave
from unittest.mock import Mock

import pytest
from runtime.config.catalog import catalog
from runtime.config.model_spec import validate
from runtime.serving.inference_execution import build_client
from runtime.serving.native_audio import encode_pcm
from tools.native_audio import publish

ROOT = Path(__file__).resolve().parents[1]
TTS = importlib.import_module("models.audio-003-neutts-mini-1.adapter")
FOLEY = importlib.import_module("models.audio-002-hunyuanvideo-foley.adapter")


@pytest.mark.parametrize("number,kind,device", [("024","image","RTX-PRO-6000"),("025","image","L40S"),
                                                 ("026","foley","L40S"),("027","tts","cpu")])
def test_private_catalog_and_image_declaration(number, kind, device):
    row = catalog(number)
    path = ROOT / "models" / row["directory"] / "model.json"
    spec = validate(json.loads(path.read_text()))
    assert (spec["kind"], spec["gpu"]) == (kind, device)
    assert spec["model_storage"] == "shared" and len(spec["revision"]) == 40
    app = importlib.import_module("models." + row["directory"] + ".app")
    assert app.app.name == row["app_name"]
    if kind == "image":
        assert build_client(spec).edit_prompt_prefix == ""
        assert spec["image"].startswith("lmsysorg/sglang@sha256:")
    else:
        assert not hasattr(app.NativeAudio, "serve")
        with pytest.raises(ValueError):
            validate({**spec, "gpu": "cpu" if kind == "foley" else "L40S"})


def test_tts_rejects_partial_results_and_unknown_voice():
    def truncated(*args, **kwargs):
        warnings.warn("the audio stopped at the 30 s limit before the end of the text: split the text into shorter calls")
    with pytest.raises(Warning):
        TTS.infer(Mock(infer=truncated), text="hello")
    for inputs in ({"text":""},{"text":"a"*513},{"text":"a","language":"xx"}):
        with pytest.raises(ValueError):
            TTS.infer(None, **inputs)


@pytest.mark.parametrize("value", [b"", "https://example.com/clip.mp4", b"x"*(16*1024*1024+1)])
def test_foley_never_treats_remote_url_or_invalid_size_as_video(value):
    with pytest.raises(ValueError):
        FOLEY.infer(None, video=value, prompt="rain")


def test_receipt_and_no_overwrite(tmp_path):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setparams((1, 2, 24000, 0, "NONE", ""))
        w.writeframes(bytes([1, 0, 2, 0, 3, 0]))
    output = buf.getvalue()
    spec = catalog("027")
    result = dict(revision=spec["revision"],wav=output,sample_rate=24000,cache_fingerprint="test")
    p=tmp_path/"sample.wav"
    receipt = publish(p, result, spec)
    with wave.open(str(p)) as wavefile:
        assert (wavefile.getframerate(),wavefile.getnframes(),wavefile.getsampwidth()) == (24000,3,2)
    assert receipt["seconds"] == 3/24000
    with pytest.raises(ValueError):
        publish(tmp_path/"bad.wav", {**result, "revision":"wrong"}, spec)
    with pytest.raises(FileExistsError):
        publish(p, result, spec)
    assert p.read_bytes() == output


def test_pcm_output_validation():
    np = pytest.importorskip("numpy")
    assert encode_pcm(np.array([0.25], dtype=np.float32), 24000, expected_rate=24000)[:4] == b"RIFF"
    for wrong in (np.zeros(50), np.array([np.nan]), np.ones((50,3))):
        with pytest.raises(ValueError):
            encode_pcm(wrong, 24000, expected_rate=24000)


def test_foley_rejects_nonzero_media_clock_before_inference(monkeypatch):
    stream = dict(width=320, height=192, duration="3.0", start_time="2.0", nb_frames="72")
    result = Mock(returncode=0, stdout=json.dumps({"streams": [stream]}))
    monkeypatch.setattr(FOLEY.subprocess, "run", lambda *a, **kw: result)
    with pytest.raises(ValueError, match="zero-based"):
        FOLEY.duration(Path("offset.mp4"))
