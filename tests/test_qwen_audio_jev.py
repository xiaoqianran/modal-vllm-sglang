"""Offline Jev contract. The optional SDK tests need the pinned 0.6.3 wheel, not weights."""
import base64
import io
import json
from pathlib import Path
import runpy
import subprocess
import sys
import wave

import pytest

from runtime.config.model_spec import discover, validate, decision_load_options
from runtime.serving.audio_decision import EXPECTED_MODEL, create_engine, decode_item, run_decisions

ROOT = Path(__file__).resolve().parents[1]
SERVICE = ROOT / "models/audio-001-qwen-audio-jev"


def wav(frames=160, rate=16000):
    out = io.BytesIO()
    with wave.open(out, "wb") as f:
        f.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        f.writeframes(b"\0\0" * frames)
    return out.getvalue()


def item(task="choice", **fields):
    request = {"question": "What can you hear?", "task": task, **fields}
    return {"request": request, "audio": [base64.b64encode(wav()).decode()]}


@pytest.mark.parametrize("task,fields", [
    ("choice", {}), ("choice", {"criteria": ["rain", "rain"]}),
    ("choice", {"criteria": [1, 2]}), ("choice", {"criteria": {"": None, "rain": None}}),
    ("score", {"criteria": ["soft", "loud"], "score_values": [1, 1]}),
    ("score", {"criteria": ["soft"]}), ("score", {"criteria": ["soft", "soft"]}),
    ("noul", {"criteria": [False, True]}), ("noul", {"score_values": [0, 1]}),
    ("noul", {"streaming": True}), ("noul", {"audio_roles": None}),
    ("noul", {"audio_roles": ["input", "reference"]}),
    ("noul", {"audio_roles": ["invalid"]}), ("noul", {"question": " "}),
    ("noul", {"question_id": ""}), ("chat", {}),
])
def test_reject_bad_metadata_before_remote(task, fields):
    with pytest.raises(ValueError):
        decode_item(item(task, **fields))


def test_wav_limits():
    for content in [b"not a WAV", wav(rate=8000), wav(0), wav()[:-4]]:
        bad = item("noul")
        bad["audio"] = [base64.b64encode(content).decode()]
        with pytest.raises(ValueError):
            decode_item(bad)
    twice = item("noul")
    twice["audio"] = [base64.b64encode(wav(frames=31 * 16000)).decode()] * 2
    with pytest.raises(ValueError, match="60 seconds"):
        decode_item(twice)


def test_local_cli_and_download_plan(tmp_path):
    (tmp_path / "clip.wav").write_bytes(wav())
    request = tmp_path / "request.json"
    request.write_text(json.dumps({"audio": ["clip.wav"], "task": "choice",
                                   "question": "Sound?", "criteria": ["rain", "knock"]}))
    plan = subprocess.run([sys.executable, str(SERVICE / "client.py"), str(request)],
                          check=True, capture_output=True, text=True)
    assert json.loads(plan.stdout) == {"mode": "plan", "requests": 1, "tasks": ["choice"]}
    download = subprocess.run([sys.executable, str(SERVICE / "download_model.py")],
                              check=True, capture_output=True, text=True)
    assert "b75807fcec42050ab711902df7d75e9ecf4c0f95" in download.stdout
    assert '"execute": false' in download.stdout


@pytest.mark.parametrize("name", ["../other.wav", "https://example.test/clip.wav",
                                  "C:/elsewhere.wav", "//server/share.wav", "/other.wav"])
def test_local_only_under_request_dir(tmp_path, name):
    request = tmp_path / "request.json"
    request.write_text(json.dumps({"audio": [name], "task": "noul", "question": "Rain?"}))
    with pytest.raises(ValueError):
        runpy.run_path(str(SERVICE / "client.py"))["load_items"](request)


def test_private_registration():
    spec = validate(json.loads((SERVICE / "decision.json").read_text()))
    assert spec["kind"] == "decision" and "command" not in spec
    assert len([x for x in spec["cache"]["required_files"] if x.startswith("part-")]) == 22
    assert not any("qwen-audio-jev" in key for key in discover())
    entry = runpy.run_path(str(SERVICE / "app.py"))
    assert entry["app"].name == spec["app_name"] and hasattr(entry["Decision"](), "decide")


@pytest.mark.parametrize("load,ram,expected", [
    ({}, 49152, {}),
    ({"safetensors_load_strategy": "auto"}, 49152, {}),
    ({"safetensors_load_strategy": "eager"}, 49152, {"safetensors_load_strategy": "eager"}),
    ({"safetensors_load_strategy": "prefetch"}, 81920, {"safetensors_load_strategy": "prefetch"}),
    ({"threads": 2}, 49152, {"model_loader_extra_config": {"enable_multithread_load": True, "num_threads": 2}}),
])
def test_lossless_load_options(load, ram, expected):
    spec = validate(json.loads((SERVICE / "decision.json").read_text()))
    assert decision_load_options(spec) == {}
    assert decision_load_options(validate(dict(spec, memory=ram, decision_load=load))) == expected


@pytest.mark.parametrize("patch", [
    {"decision_load": None}, {"decision_load": {"quantization": "fp8"}},
    {"decision_load": {"safetensors_load_strategy": "unknown"}},
    {"decision_load": {"safetensors_load_strategy": "eager", "threads": 2}},
    {"decision_load": {"threads": True}}, {"decision_load": {"threads": 8}},
    {"decision_load": {"safetensors_load_strategy": "prefetch"}},
    {"decision_load": {"safetensors_load_strategy": "prefetch"}, "memory": "81920"},
    {"decision_profile": 1},
])
def test_reject_unapproved_load_options(patch):
    spec = json.loads((SERVICE / "decision.json").read_text())
    with pytest.raises(ValueError):
        validate(dict(spec, **patch))


def test_real_sdk_passes_only_approved_load_options(tmp_path, monkeypatch):
    from types import ModuleType
    sdk = pytest.importorskip("qwen_audio_jev")
    from qwen_audio_jev import vllm_runner
    spec = validate(json.loads((SERVICE / "decision.json").read_text()))
    spec["decision_load"] = {"threads": 3}
    engine = create_engine(spec, tmp_path, tmp_path / "cache")
    assert isinstance(engine, sdk.JevVLLMModel)
    assert engine._engine is None
    received = {}
    def fake_engine(**kwargs):
        received.update(kwargs)
        return object()
    module = ModuleType("funasr.auto.auto_model_vllm")
    module.AutoModelVLLM = fake_engine
    monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setattr(vllm_runner, "inspect_hf_checkpoint",
                        lambda *args, **kwargs: {"variant": EXPECTED_MODEL, "path": str(tmp_path)})
    engine._load_engine(streaming=False)
    assert received["jev_precision"] == "reference"
    assert received["max_model_len"] == 2048
    assert received["gpu_memory_utilization"] == 0.88
    assert received["max_num_seqs"] == 2
    assert received["model_loader_extra_config"] == {"enable_multithread_load": True, "num_threads": 3}
    assert "quantization" not in received


@pytest.mark.parametrize("task", ["choice", "noul", "score"])
def test_official_sdk_with_fixture_backend(task, tmp_path):
    sdk = pytest.importorskip("qwen_audio_jev")
    from qwen_audio_jev import protocol
    request = item(task, **{
        "choice": {"criteria": ["rain", "knock"]},
        "noul": {},
        "score": {"criteria": ["soft", "loud"], "score_values": [10, 30]},
    }[task])
    request["request"]["audio_roles"] = ["reference", "comparison"]
    request["audio"] *= 2
    seen = []

    class Fixture:
        def generate(self, inputs):
            result = []
            for value in inputs:
                seen.extend(map(Path, value["audio"]))
                assert all(path.read_bytes() == wav() for path in seen)
                assert value["audio_roles"] == ["reference", "comparison"]
                env = protocol.bundle_for(value)
                env["checkpoint"] = {"variant": EXPECTED_MODEL}
                result.append({"decision": protocol.response_for(env, 0.75 if task == "noul" else [0.25, 0.75])})
            return result

    engine = sdk.JevVLLMModel(checkpoint=str(tmp_path), variant=EXPECTED_MODEL)
    engine._checkpoint_info = {"variant": EXPECTED_MODEL}
    engine._engine = Fixture()  # Only the FunASR/GPU layer is replaced.
    timings = {}
    out = run_decisions(engine, [request, request], normalize=protocol.normalize_request,
                        bundle=protocol.bundle_for, validate_response=protocol.validate_response,
                        timings=timings)
    assert set(timings) == {"validate_input_seconds", "prepare_input_seconds", "engine_call_seconds",
                            "validate_output_seconds"}
    assert all(isinstance(value, float) and value >= 0 for value in timings.values())
    assert len(out) == 2 and out[0]["model"] == EXPECTED_MODEL
    answer = out[0]["answers"]["q1"]
    assert answer[{"choice": "choice", "noul": "noul", "score": "mapped_score"}[task]] == {
        "choice": "knock", "noul": .75, "score": 25}[task]
    assert len(seen) == 4 and not any(path.exists() for path in seen)


def test_reject_wrong_variant():
    protocol = pytest.importorskip("qwen_audio_jev.protocol")
    class Wrong:
        def infer_batch(self, requests):
            return [{"model": "qwen-audio-3.1-jev-tiny", "answers": {}}]
    with pytest.raises(ValueError, match="unexpected model"):
        run_decisions(Wrong(), [item("noul")], normalize=protocol.normalize_request,
                      bundle=protocol.bundle_for, validate_response=protocol.validate_response)
