"""ACE official API adapter and local workflow contracts; no paid calls."""
import importlib
import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from pipeline.s01_build_plan import build_plan
from runtime.config.model_spec import discover, parameters, validate
from runtime.tasks.result_integrity import validate_media_record
from runtime.serving import inference_execution
from runtime.utils.files import read_json

ROOT = Path(__file__).resolve().parents[1]
SPEC_PATH = ROOT / "models/audio-001-ace-music-v1-flash/model.json"
ace = importlib.import_module("models.audio-001-ace-music-v1-flash.model_impl.client")
FLAC = b"fLaC" + bytes([128, 0, 0, 34]) + bytes(34)


def test_plan_and_model_registration():
    spec = validate(read_json(SPEC_PATH))
    assert discover()["ace-music.t2a"]["kind"] == "audio"
    assert spec["client_module"] == "models.009-ace-music-v1-flash.model_impl.client"
    from runtime.config.model_directories import import_model_module
    assert import_model_module(spec["client_module"]) is ace
    assert spec["gpu"] == "L40S"
    assert "hf_secret_name" not in spec
    plan = build_plan(ROOT / "tasks/038-ace-music-demo.json")
    assert plan["delivery"]["provider"] == "local"
    assert plan["jobs"][0]["params"]["duration"] == 30
    for invalid in (0, 601, True):
        with pytest.raises(ValueError):
            parameters(spec, {"duration": invalid})
    with pytest.raises(ValueError):
        validate({**spec, "client_module": "os"})
    entry = importlib.import_module("models.audio-001-ace-music-v1-flash.app")
    assert entry.app.name == "009-ace-music-v1-flash"


def test_sdk_only_audio_has_no_inherited_or_registered_web_method():
    from modal._partial_function import _find_partial_methods_for_user_cls, _PartialFunctionFlags
    from runtime.serving.model_runtime import Audio, Model, create_app
    from runtime.serving.snapshot_classes import Model as SnapshotModel
    from unittest.mock import patch
    import modal

    flags = _PartialFunctionFlags.WEB_INTERFACE
    for cls in (Model, SnapshotModel):
        assert "serve" in _find_partial_methods_for_user_cls(cls, flags)
    with patch.object(modal, "web_server", wraps=modal.web_server) as web_server:
        _, handle = create_app(SPEC_PATH)
        web_server.assert_not_called()
    assert handle._get_user_cls() is Audio
    assert not _find_partial_methods_for_user_cls(Audio, flags)
    assert "generate_one" in _find_partial_methods_for_user_cls(
        Audio, _PartialFunctionFlags.CALLABLE_INTERFACE)



def test_audio_snapshot_and_cache_contract(tmp_path, monkeypatch):
    from modal._partial_function import _find_partial_methods_for_user_cls, _PartialFunctionFlags
    from runtime.serving.model_runtime import create_app, client_kernel_cache_env
    from runtime.serving.snapshot_classes import Audio
    from runtime.serving import model_runtime
    from runtime.serving import process_lifecycle
    from runtime.telemetry import sampler

    spec = validate({**read_json(SPEC_PATH), "memory_snapshot": "gpu"})
    path = tmp_path / "model.json"
    path.write_text(json.dumps(spec), encoding="utf-8")
    _, handle = create_app(path)
    assert handle._get_user_cls() is Audio
    assert not _find_partial_methods_for_user_cls(Audio, _PartialFunctionFlags.WEB_INTERFACE)
    assert "capture_engine" in _find_partial_methods_for_user_cls(
        Audio, _PartialFunctionFlags.ENTER_PRE_SNAPSHOT)
    identity = dict(deployment_version="v1", spec_hash="spec", gpu_name="L40S",
                    driver_version="driver", cpu_model="cpu", cpu_flags_hash="flags")
    cache = client_kernel_cache_env(spec, identity)
    assert set(cache) == {"VLLM_CACHE_ROOT", "TRITON_CACHE_DIR",
                          "TORCHINDUCTOR_CACHE_DIR", "CUDA_CACHE_PATH"}
    assert cache != client_kernel_cache_env(spec, {**identity, "driver_version": "new"})
    assert not client_kernel_cache_env(spec, {**identity, "gpu_name": None})
    assert not client_kernel_cache_env({**spec, "client_module": None}, identity)
    assert client_kernel_cache_env({**spec, "service": "other"}, identity) == cache
    obj = Audio()
    obj.spec = spec
    obj.volume = Mock()
    obj.telemetry = Mock()
    obj.process = Mock()
    obj.cache_fingerprint = "fingerprint"
    obj.engine_initialization_seconds = 193.0
    obj.snapshot_origin = {**identity, "container_id": "original"}
    obj.snapshot_capture_id = "capture"
    monkeypatch.setattr(model_runtime, "verify_cache", Mock(return_value=({}, "fingerprint")))
    monkeypatch.setattr(model_runtime, "snapshot_environment",
                        Mock(return_value={**identity, "container_id": "restored"}))
    monkeypatch.setattr(sampler, "ResourceMonitor", Mock(return_value=Mock(snapshot=Mock(return_value={}))))
    ready = Mock()
    monkeypatch.setattr(ace, "wait_ready", ready)
    health = Mock()
    monkeypatch.setattr(process_lifecycle, "wait_for_health", health)
    monitor = Mock()
    monkeypatch.setattr(process_lifecycle, "monitor_processes", monitor)
    popen = Mock()
    monkeypatch.setattr(model_runtime.subprocess, "Popen", popen)
    obj._start()
    ready.assert_called_once()
    health.assert_not_called()
    popen.assert_not_called()
    assert monitor.call_args.args[0] == (obj.process,)
    assert obj.snapshot_startup_evidence["restored_from_capture"]
    assert obj.engine_initialization_seconds == 193.0



def test_ace_model_view_keeps_lock_outside_weights(tmp_path, monkeypatch):
    source = tmp_path / "weights"
    source.mkdir()
    (source / "config.json").write_text("{}", encoding="utf-8")
    (source / "lm").mkdir()
    view = tmp_path / "view"
    view.mkdir()
    monkeypatch.setattr(ace, "mkdtemp", lambda **_: str(view))
    links = Mock()
    monkeypatch.setattr(Path, "symlink_to", links)
    assert ace.local_model_view(source) == view
    assert links.call_count == 2
    (view / ".acemusic-models.lock").touch()
    assert not (source / ".acemusic-models.lock").exists()


def test_one_submission_and_complete_flac(monkeypatch):
    client = ace.build_client({"port": 23765})
    job_id = "1" * 32
    reads = Mock(side_effect=[
        json.dumps({"id": job_id, "status": "created"}).encode(),
        b'{"status":"complete"}', FLAC])
    monkeypatch.setattr(client, "_read", reads)
    monkeypatch.setattr(ace.time, "sleep", lambda _: None)
    payload = {"prompt": "piano", "seed": 3, "duration": 30, "lyrics": ""}
    assert client.generate(payload, timeout=10) == (FLAC, ".flac")
    assert reads.call_args_list[0].args == ("/api/sessions",)
    assert json.loads(reads.call_args_list[0].kwargs["body"]) == {
        "caption": "piano", "seed": 3, "duration": 30, "lyrics": ""}
    assert reads.call_args_list[-1].args == (f"/api/sessions/{job_id}/flac",)
    assert sum(call.kwargs.get("body") is not None for call in reads.call_args_list) == 1
    reads.reset_mock(side_effect=True)
    reads.side_effect = TimeoutError("ambiguous POST")
    with pytest.raises(TimeoutError):
        client.generate(payload, timeout=10)
    reads.assert_called_once()


def test_invalid_audio_payload_fails_before_submit_checkpoint(tmp_path, monkeypatch):
    spec = validate(read_json(SPEC_PATH))

    class Client:
        def validate_payload(self, payload):
            raise ValueError("ACE Music request exceeds 64 KiB")

        def generate(self, payload, *, timeout):
            raise AssertionError("generate must not be called")

    monkeypatch.setattr(inference_execution, "Path",
                        lambda *p: tmp_path if p == ("/data",) else Path(*p))
    volume = Mock()
    item = {"id": "song", "prompt": "piano", "seed": 7}
    with pytest.raises(ValueError, match="64 KiB"):
        next(inference_execution.execute(
            spec, [item], "demo", volume, client_factory=lambda _: Client()))
    volume.commit.assert_not_called()


def test_audio_execution_receipt_is_collectable(tmp_path, monkeypatch):
    spec = validate(read_json(SPEC_PATH))
    client = Mock(spec=inference_execution.GenerationClient)
    client.generate.return_value = FLAC, ".flac"
    monkeypatch.setattr(inference_execution, "Path",
                        lambda *p: tmp_path if p == ("/data",) else Path(*p))
    volume = Mock()
    item = {"id": "song", "prompt": "piano", "seed": 7}
    def run():
        return next(inference_execution.execute(
            spec, [item], "demo", volume, client_factory=lambda _: client))
    receipt = run()
    assert receipt["type"] == "audio" and receipt["file"] == "song.flac"
    validate_media_record({"id": "song", "kind": "audio"}, receipt)
    validate_media_record({"id": "song"}, receipt)
    with pytest.raises(ValueError):
        validate_media_record({"id": "song", "kind": "image"}, receipt)
    assert run() == receipt
    client.generate.assert_called_once()


def test_direct_workflow_collects_audio_once(tmp_path):
    import hashlib
    import shutil
    from orchestration import sdk, state
    from pipeline.s01_build_plan import new_run
    from runtime.config.storage import volume_key
    from runtime.telemetry.recorder import close_local
    from tests.scheduler_helpers import drain
    from tests.test_sdk_orchestration import FakeBackend

    class AudioBackend(FakeBackend):
        def poll(self, record):
            kind, item, prefix = self.submissions[0]
            assert kind == "audio"
            filename = item["id"] + ".flac"
            self.files[volume_key("/" + prefix + "/" + filename)] = FLAC
            return {"id": item["id"], "file": filename, "bytes": len(FLAC),
                    "status": "completed", "type": "audio",
                    "sha256": hashlib.sha256(FLAC).hexdigest(),
                    "intent_hash": record["intent_hash"],
                    "execution_hash": record["execution_hash"]}

    shutil.copytree(ROOT / "workflows", tmp_path / "workflows")
    task = tmp_path / "tasks/038-ace-music-demo.json"
    state.save(task, read_json(ROOT / "tasks/038-ace-music-demo.json"))
    directory = new_run(build_plan(task, root=tmp_path), root=tmp_path)
    backend = AudioBackend()
    try:
        drain(directory, backend=backend)
        drain(directory, backend=backend)
        _, current = sdk.snapshot(directory)
        record = next(iter(current["jobs"].values()))
        assert record["status"] == "completed"
        artifact = record["local_artifact"]
        assert artifact["type"] == "audio"
        assert (state.media_directory(directory) / artifact["path"]).read_bytes() == FLAC
        assert len(backend.submissions) == 1
    finally:
        close_local(tmp_path / ".runtime/logs")


def test_fast_start_profile_is_isolated_and_pins_patch(tmp_path):
    import shlex
    from runtime.config.model_cache import component_specs

    base = validate(read_json(SPEC_PATH))
    candidate = validate(read_json(SPEC_PATH.with_name("model.fast-start.json")))
    assert candidate["app_name"] != base["app_name"]
    assert candidate["gpu"] == base["gpu"] == "L40S"
    assert candidate["command"] == base["command"]
    assert component_specs(candidate) == component_specs(base)
    assert candidate["memory_snapshot"] == "off"
    assert candidate["max_inputs"] == candidate["max_containers"] == 1
    assert candidate["env"]["ACEMUSIC_COMPILE"] == "0"
    assert candidate["build_commands"][:-1] == base["build_commands"]
    assert "\n" not in candidate["build_commands"][-1]
    patch = shlex.split(candidate["build_commands"][-1])
    assert patch[:2] == ["python", "-c"]
    source = tmp_path / "lm.py"
    # A minimal valid shape with the exact pinned anchor.
    source.write_text("MAX_NUM_SEQS = 4\ndef init(current_platform):\n    if False:\n        pass\n    else:\n        if False:\n            pass\n        elif current_platform.is_cuda():\n            pass\n", encoding="utf-8")
    script = patch[2].replace("/opt/ace/acemusic/backend/pytorch/lm.py", source.as_posix())
    exec(compile(script, "<ace-fast-start-patch>", "exec"), {})
    result = source.read_text()
    assert "MAX_NUM_SEQS = 1" in result
    assert '"mode": "NONE"' in result
    assert '"cudagraph_mode": "FULL_DECODE_ONLY"' in result
    assert '"cudagraph_capture_sizes": [1]' in result
    with pytest.raises(RuntimeError, match="patch anchor"):
        exec(compile(script, "<ace-fast-start-patch>", "exec"), {})
    entry = importlib.import_module("models.audio-001-ace-music-v1-flash.app_fast_start")
    assert entry.app.name == candidate["app_name"]


def test_nanovllm_l40s_profile_is_isolated_bf16_and_reuses_weights():
    base = validate(read_json(SPEC_PATH))
    candidate_path = SPEC_PATH.with_name("model.nanovllm.json")
    candidate = validate(read_json(candidate_path))
    from runtime.config.model_cache import component_specs

    assert candidate["app_name"] == "009-ace-music-v1-flash-nanovllm"
    assert candidate["app_name"] != base["app_name"]
    assert candidate["gpu"] == base["gpu"] == "L40S"
    assert candidate["memory_snapshot"] == "off"
    assert candidate["command"][candidate["command"].index("--lm-backend") + 1] == "nanovllm"
    assert candidate["command"][candidate["command"].index("--bits") + 1] == "16"
    assert candidate["cache"] == base["cache"]
    assert component_specs(candidate) == component_specs(base)
    assert candidate["client_module"] == base["client_module"]
    entry = importlib.import_module("models.audio-001-ace-music-v1-flash.app_nanovllm")
    assert entry.app.name == candidate["app_name"]


def test_backend_eval_fixture_and_isolated_profiles():
    fixture = read_json(ROOT / "tests/fixtures/ace-music-backend-eval-v1.json")
    assert fixture["gpu"] == "L40S" and fixture["precision"] == "BF16"
    assert fixture["duration"] == 30 and fixture["seeds"] == [42, 123]
    assert len(fixture["items"]) == 6
    assert len({item["prompt"] for item in fixture["items"]}) == 3
    assert {item["seed"] for item in fixture["items"]} == {42, 123}
    for backend in ("nanovllm", "vllm"):
        spec = validate(read_json(SPEC_PATH.with_name(f"model.{backend}-eval.json")))
        assert spec["app_name"].endswith(f"-{backend}-eval")
        assert spec["gpu"] == "L40S"
        assert spec["command"][spec["command"].index("--lm-backend") + 1] == backend
        assert spec["command"][spec["command"].index("--bits") + 1] == "16"
        assert spec["cache"] == read_json(SPEC_PATH)["cache"]
        entry = importlib.import_module(f"models.audio-001-ace-music-v1-flash.app_{backend}_eval")
        assert entry.app.name == spec["app_name"]



def test_eval_profiles_only_change_backend_and_experiment_identity():
    base = validate(read_json(SPEC_PATH))
    vllm = validate(read_json(SPEC_PATH.with_name("model.vllm-eval.json")))
    nano = validate(read_json(SPEC_PATH.with_name("model.nanovllm-eval.json")))
    assert {key for key in set(base) | set(vllm) if base.get(key) != vllm.get(key)} == {
        "app_name", "startup_timeout",
    }
    assert {key for key in set(vllm) | set(nano) if vllm.get(key) != nano.get(key)} == {
        "app_name", "command",
    }
    command = list(vllm["command"])
    command[command.index("--lm-backend") + 1] = "nanovllm"
    assert command == nano["command"]
    assert discover()["ace-music.t2a"]["app_name"] == base["app_name"]


def test_backend_benchmark_offline_plan_and_invalid_fixture():
    import copy
    import runpy

    build = runpy.run_path(str(ROOT / "scripts/benchmark_ace_backends.py"))["build_plan"]
    vllm, nano = build("vllm"), build("nanovllm")
    assert vllm["mode"] == nano["mode"] == "offline-plan"
    assert vllm["app_name"] != nano["app_name"]
    assert vllm["sample_count"] == nano["sample_count"] == 6
    assert vllm["fixture_digest"] == nano["fixture_digest"]
    assert vllm["spec_digest"] != nano["spec_digest"]
    fixture = copy.deepcopy(vllm["fixture"])
    fixture["items"][1]["id"] = fixture["items"][0]["id"]
    with pytest.raises(ValueError, match="duplicate"):
        build("vllm", fixture)
    fixture = copy.deepcopy(vllm["fixture"])
    fixture["items"][0]["params"]["duration"] = 31
    with pytest.raises(ValueError, match="matching instrumental"):
        build("vllm", fixture)
    with pytest.raises(ValueError, match="Unsupported"):
        build("unknown")


def test_backend_benchmark_cli_offline(tmp_path):
    import subprocess
    import sys

    script = ROOT / "scripts/benchmark_ace_backends.py"
    result = subprocess.run([sys.executable, str(script), "--help"],
                            cwd=tmp_path, capture_output=True, check=True, text=True)
    assert "--backend" in result.stdout
    result = subprocess.run([sys.executable, str(script), "--backend", "nanovllm"],
                            cwd=tmp_path, capture_output=True, check=True, text=True,
                            encoding="utf-8")
    assert json.loads(result.stdout)["app_name"] == "009-ace-music-v1-flash-nanovllm-eval"
    assert list(tmp_path.iterdir()) == []


def test_piano_score_reads_final_abc_across_pages_without_regeneration():
    assert read_json(SPEC_PATH)["defaults"]["abc"] is True
    api = ace.AceMusicClient(23765)
    api._read = Mock(side_effect=[
        json.dumps({"events": [{"event": "metadata", "metadata": {"bpm": 67}},
                               {"event": "abc", "text": "draft"}] + [{"event": "audio"}] * 254}),
        json.dumps({"events": [{"event": "abc_final", "text": " final "}]})
    ])
    key = "a" * 32
    assert api.score_details(key) == {"score": "final", "plan": {"bpm": 67}}
    assert [call.args[0] for call in api._read.call_args_list] == [
        f"/api/sessions/{key}/events?since={offset}" for offset in (0, 256)]
