"""Compute placement regression: register or intercept locally, never run cloud jobs."""
import importlib
import json
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace
from unittest.mock import patch

import modal
import pytest

from runtime.serving.native_audio import create_app

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("directory,region", [
    ("audio-003-neutts-mini-1", None),
    ("audio-002-hunyuanvideo-foley", "us"),
])
def test_audio_compute_placement(directory, region):
    original_cls = modal.App.cls
    with patch("runtime.serving.native_audio.build_image", return_value=modal.Image.debian_slim()), \
            patch("runtime.serving.native_audio.model_mounts", return_value={}), \
            patch.object(modal.App, "cls", autospec=True, side_effect=original_cls) as register:
        create_app(ROOT / "models" / directory / "model.json")
    if region is None:
        assert "region" not in register.call_args.kwargs
    else:
        assert register.call_args.kwargs["region"] == region


@pytest.mark.parametrize("phase", ["environment", "gpu"])
def test_vidu_never_registers_unrestricted_compute(phase, tmp_path, monkeypatch):
    directory = ROOT / "models/video-004-vidu-s3"
    monkeypatch.syspath_prepend(str(directory))
    monkeypatch.setitem(sys.modules, "benchmark",
                        importlib.import_module("models.video-004-vidu-s3.benchmark"))
    entry = runpy.run_path(str(directory / "acceptance.py"))
    for key in ("MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET", "MODAL_SERVER_URL"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("MODAL_PROFILE", "test")
    monkeypatch.setenv("MODAL_ENVIRONMENT", "main")
    args = ["acceptance.py", "--phase", phase, "--profile", "test", "--workspace", "test",
            "--run-id", "local-fixture", "--output", str(tmp_path / "receipt.json"), "--execute"]
    if phase == "gpu":
        config = json.loads((directory / "model.candidate.json").read_text(encoding="utf-8"))
        preflight = tmp_path / "preflight.json"
        preflight.write_text(json.dumps(dict(status="passed", sglang="1.0.1", perf_logger_check=True,
            workspace="test", environment="main", image_ref=config["image"], operation="editing-pro",
            fingerprint="f" * 64)), encoding="utf-8")
        args.extend(["--preflight", str(preflight)])
    monkeypatch.setattr(sys, "argv", args)
    monkeypatch.setitem(entry["main"].__globals__, "build_image", lambda *_a, **_k: modal.Image.debian_slim())
    monkeypatch.setitem(entry["main"].__globals__, "model_mounts", lambda *_a, **_k: {})

    class StopBeforeCloud(Exception):
        pass

    # Intercept the real CLI registration before app.run or spawn.
    workspace = SimpleNamespace(hydrate=lambda: SimpleNamespace(name="test"))
    with patch.object(modal.Workspace, "from_context", return_value=workspace):
        with patch.object(modal.App, "function", autospec=True, side_effect=StopBeforeCloud) as register:
            with pytest.raises(StopBeforeCloud):
                entry["main"]()
    assert register.call_args.kwargs["region"] == "ap-southeast"
    assert register.call_args.kwargs["gpu"] == ("B200" if phase == "gpu" else None)
