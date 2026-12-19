"""Offline contracts for model adapters, receipts and workflow order."""
import hashlib
from pathlib import Path
from unittest.mock import Mock

import pytest

from orchestration.sdk import cloud_artifact
from pipeline.s01_build_plan import dependency_order
from runtime.serving import inference_execution as engine
from runtime.utils.media import media_suffix
from runtime.utils.outputs import record_artifact


def test_stable_dependency_waves():
    steps = {"mix": {"deps": ["video", "music"]}, "frame": {"deps": []},
             "video": {"deps": ["frame"]}, "music": {"deps": []}}
    assert dependency_order(steps) == ["frame", "music", "video", "mix"]
    steps["frame"]["deps"] = ["mix"]
    with pytest.raises(ValueError, match="cycle"):
        dependency_order(steps)


def test_audio_headers_are_distinct():
    assert media_suffix(b"RIFF1234WAVE", "audio") == ".wav"
    assert media_suffix(b"fLaC" + bytes([128, 0, 0, 34]), "audio") == ".flac"
    for invalid in (b"fLaC", b"RIFF1234WEBP", b"0000ftyp" + bytes(24)):
        with pytest.raises(ValueError):
            media_suffix(invalid, "audio")
    with pytest.raises(ValueError):
        engine.build_client({"kind": "audio"})


def test_plugin_receipts_and_recovery(tmp_path, monkeypatch):
    monkeypatch.setattr(engine, "Path", lambda *p: tmp_path if p == ("/data",) else Path(*p))
    spec = dict(kind="audio", operation="t2a", model="fixture", defaults={}, options={})
    item = dict(id="song", prompt="piano", seed=3)
    volume = Mock()
    audio = b"RIFF1234WAVE" + bytes(32)
    client = Mock(spec=engine.GenerationClient)
    client.generate.return_value = audio, ".wav"

    def run():
        return next(engine.execute(spec, [item], "demo", volume, client_factory=lambda _: client))

    result = run()
    assert result["status"] == "completed" and run() == result
    target = tmp_path / "demo/song.wav"
    expected = dict(type="audio", path="demo/song.wav", size=len(audio),
                    sha256=hashlib.sha256(audio).hexdigest())
    assert record_artifact(tmp_path, target, "audio") == expected
    assert cloud_artifact(dict(result=result, prefix="demo"), "audio") == dict(expected, storage="volume")
    target.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="damaged"):
        run()
    client.generate.assert_called_once()
