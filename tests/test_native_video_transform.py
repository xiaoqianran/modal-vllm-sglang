"""Real Task/SDK/worker/receipt with silent video fixtures; substitute only paid inference."""
import importlib
import json
from pathlib import Path
import shutil
import subprocess
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from orchestration import sdk, state, workflow_recovery
from orchestration.protocol import run_id
from pipeline.s01_build_plan import ROOT, build_plan, new_run
from pipeline.s02_submit_shots import payload_for
from runtime.config.storage import volume_key
from runtime.delivery.huggingface import archive_request
from runtime.serving.inference_execution import execute
from runtime.tasks.task_spec import result_prefix
from runtime.utils.files import read_json, sha256_file
from tests.test_sdk_reuse import Volume


class Registry(dict):
    def put(self, key, value, *, skip_if_exists):
        if key in self and skip_if_exists:
            return False
        self[key] = value
        return True


@pytest.fixture
def task(tmp_path):
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("FFmpeg required for silent MP4 fixture")
    video = tmp_path / "input.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i",
                    "color=red:size=64x48:rate=12", "-t", "0.5", "-an",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", str(video)], check=True)
    target = tmp_path / "workflows/relayvsr-v2v.json"
    target.parent.mkdir()
    shutil.copyfile(ROOT / "workflows/relayvsr-v2v.json", target)
    task_file = tmp_path / "tasks/098-native.json"
    state.save(task_file, {"version": 1, "name": "098-native", "workflow": "relayvsr-v2v",
                           "delivery": {"provider": "local"},
                           "items": [{"id": "001", "video": {"file": "input.mp4"}}]})
    return task_file, video


@pytest.mark.parametrize("failure", [None, "corrupt input", "gpu interruption", "wrong dimensions"])
def test_real_sdk_task_and_native_adapter(tmp_path, task, monkeypatch, failure):
    task_file, video = task
    plan = build_plan(task_file, root=tmp_path)
    hf_task = read_json(task_file)
    hf_task["delivery"] = {"provider": "both", "bucket": "test/isolated"}
    state.save(task_file, hf_task)
    hf_plan = build_plan(task_file, root=tmp_path)
    job = plan["jobs"][0]
    assert set(job["inputs"]) == {"video"}
    spec = plan["services"]["relayvsr"]["spec"]
    directory = new_run(plan, root=tmp_path)
    frozen = directory / job["inputs"]["video"]["path"]
    assert sha256_file(frozen) == sha256_file(video)
    volume = Volume()
    remote = tmp_path / "mounted"
    remote.mkdir()

    def commit():
        for file in remote.rglob("*"):
            if file.is_file():
                volume.files[volume_key("/" + file.relative_to(remote).as_posix())] = file.read_bytes()

    volume.commit = commit
    with patch("runtime.serving.modal_setup.model_volume", return_value=volume):
        backend = sdk.Backend()
    payload = payload_for(directory, plan, "001", backend)
    job = payload["plan"]["jobs"][0]
    binding = job["inputs"]["video"]
    assert binding["type"] == "video" and binding["storage"] == "volume"
    identity = run_id(plan, "001")
    manifest = workflow_recovery.publish_plan(volume, payload, identity, plan["volume"])
    assert workflow_recovery.load_plan(volume, identity, plan["volume"]) == manifest
    video.unlink()
    frozen.unlink()
    backend.managed_workflow = True
    item = sdk.item_for(directory, job, payload["initial_jobs"], spec, backend)
    assert set(item) >= {"video_artifact", "operation"} and "prompt" not in item and "seed" not in item
    prefix = result_prefix(spec, plan["project"], plan["scene"], "v2v")
    ref = item["video_artifact"]
    if failure == "corrupt input":
        volume.files[volume_key("/" + ref["path"])] += b"x"
    module = importlib.import_module(spec["client_module"])
    engine_root = tmp_path / "engine"
    engine_root.mkdir()
    config = engine_root / "config.json"
    config.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(module, "ROOT", engine_root)
    monkeypatch.setattr(module, "CONFIG", config)
    monkeypatch.setattr(module, "verify_cache", lambda *a, **k: ({"model": engine_root}, "cache"))
    real_run = subprocess.run
    calls = []

    def run(argv, **kwargs):
        if argv[0] != "bash":
            return real_run(argv, **kwargs)
        calls.append(argv)
        assert "--task" in argv and argv[argv.index("--task") + 1] == "sr"
        if failure == "gpu interruption":
            raise subprocess.TimeoutExpired(argv, 1)
        source = argv[argv.index("--video_path") + 1]
        assert sha256_file(source) == ref["sha256"]
        raw = argv[argv.index("--save_result_path") + 1]
        dims = "64:48" if failure == "wrong dimensions" else "128:96"
        return real_run(["ffmpeg", "-v", "error", "-y", "-i", source, "-vf",
                         "scale=" + dims, "-an", "-c:v", "libx264", str(raw)], check=True)

    monkeypatch.setattr(module.subprocess, "run", run)
    spawn_attempts = []

    def worker(item, prefix, fingerprint, expected_spec_hash, **kwargs):
        spawn_attempts.append(item["id"])
        with patch("runtime.serving.inference_execution.Path",
                   side_effect=lambda p: remote if p == "/data" else Path(p)):
            result = next(execute(spec, [item], prefix, volume, fingerprint,
                                  ensure_engine=lambda: module.check_environment(spec),
                                  client_factory=module.build_client))
        return SimpleNamespace(object_id="fc-native", result=result)

    backend.modal = Mock()
    backend.modal.Dict.from_name.return_value = Registry()
    backend.modal.Cls.from_name.return_value.return_value.generate_one.spawn.side_effect = worker
    if failure:
        with pytest.raises((OSError, ValueError, subprocess.TimeoutExpired)):
            backend.submit(spec, item, prefix, "cache")
        with pytest.raises(RuntimeError, match="acceptance unknown"):
            backend.submit(spec, item, prefix, "cache")
        assert len(spawn_attempts) == 1
        assert len(calls) == (0 if failure == "corrupt input" else 1)
        assert not list((remote / prefix).glob("*.mp4"))
        metadata = remote / prefix / (item["id"] + ".json")
        assert not metadata.exists() or read_json(metadata)["status"] == "submitting"
        return

    assert backend.submit(spec, item, prefix, "cache") == "fc-native"
    assert backend.submit(spec, item, prefix, "cache") == "fc-native"
    assert len(spawn_attempts) == len(calls) == 1
    metadata = remote / prefix / (item["id"] + ".json")
    row = read_json(metadata)
    assert row["status"] == "completed" and "job_id" not in row
    assert module.probe(remote / prefix / row["file"])[:2] == (128, 96)
    record = {"result": row, "prefix": prefix, "id": row["id"],
              "intent_hash": row["intent_hash"], "execution_hash": row["execution_hash"]}
    record["artifacts"] = {"video": sdk.cloud_artifact(record, "video")}
    from runtime.delivery import outbox
    intent = outbox.make_intent(job, record, hf_plan)
    assert intent["kind"] == "video" and intent["delivery"]["bucket"] == "test/isolated"
    assert archive_request(job, record, hf_plan)["artifact"] == record["artifacts"]["video"]
    local = backend.download(directory, job, record, plan)
    assert local["sha256"] == row["sha256"]
    with patch("runtime.serving.inference_execution.Path",
               side_effect=lambda p: remote if p == "/data" else Path(p)):
        assert next(execute(spec, [item], prefix, volume, "cache", client_factory=module.build_client)) == row
    assert len(calls) == 1


def test_reject_wrong_media_before_upload(tmp_path, task):
    task_file, video = task
    video.write_bytes(b"\x89PNG\r\n\x1a\n" + b"x" * 40)
    with pytest.raises(ValueError, match="MP4"):
        build_plan(task_file, root=tmp_path)
