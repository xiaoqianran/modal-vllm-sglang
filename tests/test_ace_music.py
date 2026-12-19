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
SPEC_PATH = ROOT / "models/009-ace-music-v1-flash/model.json"
ace = importlib.import_module("models.009-ace-music-v1-flash.model_impl.client")
FLAC = b"fLaC" + bytes([128, 0, 0, 34]) + bytes(34)


def test_plan_and_model_registration():
    spec = validate(read_json(SPEC_PATH))
    assert discover()["ace-music.t2a"]["kind"] == "audio"
    assert spec["client_module"] == ace.__name__
    assert spec["gpu"] == "L40S"
    assert spec["hf_secret_name"] == "huggingface-secret"
    plan = build_plan(ROOT / "tasks/038-ace-music-demo.json")
    assert plan["delivery"]["provider"] == "local"
    assert plan["jobs"][0]["params"]["duration"] == 30
    for invalid in (0, 601, True):
        with pytest.raises(ValueError):
            parameters(spec, {"duration": invalid})
    with pytest.raises(ValueError):
        validate({**spec, "client_module": "os"})
    entry = importlib.import_module("models.009-ace-music-v1-flash.app")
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


def test_one_submission_and_complete_flac(monkeypatch):
    client = ace.build_client({"port": 23765})
    job_id = "1" * 32
    reads = Mock(side_effect=[
        json.dumps({"id": job_id, "status": "running"}).encode(),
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
