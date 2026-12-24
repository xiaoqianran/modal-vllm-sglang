"""Real Task/SDK/worker/receipt with silent video fixtures; substitute only paid inference."""
import importlib
import json
from pathlib import Path
import shutil
import subprocess
from threading import Condition, Event, Lock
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
def task(tmp_path, request):
    service = getattr(getattr(request.node, 'callspec', None), 'params', {}).get('service', 'relayvsr')
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("FFmpeg required for silent MP4 fixture")
    video = tmp_path / "input.mp4"
    dimensions = "1920x1080" if service == "flashvsr" else "64x48"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i",
                    f"color=red:size={dimensions}:rate=12", "-t", "0.5", "-an",
                    "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", str(video)], check=True)
    target = tmp_path / "workflows" / f"{service}-v2v.json"
    target.parent.mkdir()
    shutil.copyfile(ROOT / "workflows" / f"{service}-v2v.json", target)
    task_file = tmp_path / "tasks/098-native.json"
    state.save(task_file, {"version": 1, "name": "098-native", "workflow": service + "-v2v",
                           "delivery": {"provider": "local"},
                           "items": [{"id": "001", "video": {"file": "input.mp4"}}]})
    return task_file, video


@pytest.mark.parametrize(("service", "failure"), [
    ("relayvsr", None), ("seedvr2", None), ("flashvsr", None),
    ("relayvsr", "corrupt input"), ("relayvsr", "gpu interruption"), ("relayvsr", "wrong dimensions"),
])
def test_real_sdk_task_and_native_adapter(tmp_path, task, monkeypatch, service, failure):
    task_file, video = task
    plan = build_plan(task_file, root=tmp_path)
    hf_task = read_json(task_file)
    hf_task["delivery"] = {"provider": "both", "bucket": "test/isolated"}
    state.save(task_file, hf_task)
    hf_plan = build_plan(task_file, root=tmp_path)
    job = plan["jobs"][0]
    assert set(job["inputs"]) == {"video"}
    spec = plan["services"][service]["spec"]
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
    if service == "relayvsr":
        monkeypatch.setattr(module, "ROOT", engine_root)
        monkeypatch.setattr(module, "CONFIG", config)
    if service == "seedvr2":
        which = shutil.which
        monkeypatch.setattr(shutil, "which", lambda name: str(engine_root / "tela") if name == "tela" else which(name))
    if service == "flashvsr":
        monkeypatch.setattr(module, "ROOT", engine_root)
        (engine_root / "inference").mkdir()
        (engine_root / "inference/run_stream.py").touch()
        (engine_root / "turbo").mkdir()
        (engine_root / "TCDecoder.ckpt").touch()
    monkeypatch.setattr(module, "verify_cache", lambda *a, **k: ({"model": engine_root}, "cache"))
    from runtime.serving import video_transform
    real_cadence = video_transform.frame_cadence
    cadence_checks = []
    def cadence(path, fps):
        cadence_checks.append(path)
        return real_cadence(path, fps)
    monkeypatch.setattr(video_transform, "frame_cadence", cadence)
    real_run = subprocess.run
    calls = []

    def run(argv, **kwargs):
        expected_command = {"relayvsr": "bash", "seedvr2": "tela", "flashvsr": "/opt/venv/bin/python"}[service]
        if argv[0] != expected_command:
            return real_run(argv, **kwargs)
        calls.append(argv)
        if service == "relayvsr":
            assert "--task" in argv and argv[argv.index("--task") + 1] == "sr"
        elif service == "seedvr2":
            assert ":x2:quant=bf16:vae=" in argv[argv.index("--upscaler") + 1]
        else:
            assert argv[argv.index("--height") + 1] == "2176" and argv[argv.index("--mode") + 1] == "turbo"
            assert (engine_root / "ckpts/turbo").resolve() == (engine_root / "turbo").resolve()
            assert (engine_root / "ckpts/TCDecoder.ckpt").resolve() == (engine_root / "TCDecoder.ckpt").resolve()
        if failure == "gpu interruption":
            raise subprocess.TimeoutExpired(argv, 1)
        input_flag, output_flag = {"relayvsr": ("--video_path", "--save_result_path"),
                                  "seedvr2": ("-i", "-o"), "flashvsr": ("--input", "--output")}[service]
        source = argv[argv.index(input_flag) + 1]
        assert sha256_file(source) == ref["sha256"]
        raw = argv[argv.index(output_flag) + 1]
        dims = "3840:2176" if service == "flashvsr" else ("64:48" if failure == "wrong dimensions" else "128:96")
        return real_run(["ffmpeg", "-v", "error", "-y", "-i", source, "-vf",
                         "scale=" + dims, "-an", "-c:v", "libx264", "-preset", "ultrafast", str(raw)], check=True)

    monkeypatch.setattr(module.subprocess, "run", run)
    from runtime.serving.model_runtime import VideoTransform
    from runtime.telemetry.recorder import Recorder
    model = VideoTransform()
    model.spec, model.volume, model.cache_fingerprint = spec, volume, "cache"
    model.telemetry, model.resources = Recorder(), Mock()
    model.resources.snapshot.return_value = {}
    model.output_condition, model.active_outputs = Condition(), set()
    model.batch_lock, model.engine_lock, model.stopping = Lock(), Lock(), Event()
    model.result_writer, model.video_uncertain, model.monitor = Mock(), False, None
    spawn_attempts = []

    def worker(item, prefix, fingerprint, expected_spec_hash, **kwargs):
        spawn_attempts.append(item["id"])
        path = lambda p: remote if p == "/data" else Path(p)
        with patch("runtime.serving.inference_execution.Path", side_effect=path), patch(
                "runtime.serving.model_runtime.Path", side_effect=path), patch(
                "runtime.serving.model_runtime.modal.current_input_id", return_value="in-native"):
            result = VideoTransform.generate_one._get_raw_f()(model, item, prefix, fingerprint,
                                                               expected_spec_hash, **kwargs)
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
    assert len(cadence_checks) == 2  # one source preflight, one output; not twice per source
    metadata = remote / prefix / (item["id"] + ".json")
    row = read_json(metadata)
    assert row["status"] == "completed" and "job_id" not in row
    assert module.probe(remote / prefix / row["file"])[:2] == ((3840, 2160) if service == "flashvsr" else (128, 96))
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


def test_video_output_can_feed_transform_without_downloading(tmp_path):
    workflow = {"version": 1, "id": "native-chain", "steps": [
        {"id": "generate", "uses": "pika.t2va", "inputs": {"prompt": {"ref": "input.prompt"}}},
        {"id": "upscale", "uses": "seedvr2.v2v", "inputs": {"video": {"ref": "generate.video"}}},
    ], "outputs": {"video": {"ref": "upscale.video"}}}
    state.save(tmp_path / "workflows/native-chain.json", workflow)
    task = tmp_path / "tasks/098-native.json"
    state.save(task, {"version": 1, "name": "098-native", "workflow": "native-chain",
                      "items": [{"id": "001", "prompt": "A still red square"}]})
    plan = build_plan(task, root=tmp_path)
    directory = new_run(plan, root=tmp_path)
    volume = Volume()
    with patch("runtime.serving.modal_setup.model_volume", return_value=volume):
        backend = sdk.Backend()
    payload = payload_for(directory, plan, "001", backend)
    identity = run_id(plan, "001")
    workflow_recovery.publish_plan(volume, payload, identity, plan["volume"])
    generate, upscale = plan["jobs"]
    spec = plan["services"]["seedvr2"]["spec"]
    assert sdk.item_for(directory, upscale, payload["initial_jobs"], spec, backend) is None
    artifact = {"type": "video", "path": "model-results/pika/example/result.mp4",
                "sha256": "a" * 64, "size": 100 * 1024 * 1024, "storage": "volume"}
    records = {generate["key"]: {"status": "completed", "artifacts": {"video": artifact}}}
    reads = list(volume.reads)
    item = sdk.item_for(directory, upscale, records, spec, backend)
    assert item["video_artifact"] == {key: artifact[key] for key in ("path", "sha256", "size")}
    assert "seed" not in item and "prompt" not in item and volume.reads == reads
    bad = {**artifact, "type": "image"}
    records[generate["key"]]["artifacts"]["video"] = bad
    with pytest.raises(ValueError, match="kind mismatch"):
        sdk.item_for(directory, upscale, records, spec, backend)
    workflow["steps"][0]["uses"] = "moss.t2i"
    workflow["steps"][1]["inputs"]["video"]["ref"] = "generate.image"
    state.save(tmp_path / "workflows/native-chain.json", workflow)
    with pytest.raises(ValueError, match="Type mismatch"):
        build_plan(task, root=tmp_path)


def test_audio_track_loss_is_rejected_without_generating_audio(tmp_path):
    from fractions import Fraction
    from runtime.serving.video_transform import validate_output
    target = tmp_path / "result.mp4"
    target.write_bytes(bytes(4) + b"ftyp" + bytes(56))
    source_info = (64, 48, Fraction(12), 0.5, 1, 6)
    # Synthetic metadata only; no audio is created.
    with patch("runtime.serving.video_transform.probe", return_value=(128, 96, Fraction(12), 0.5, 0)):
        with pytest.raises(ValueError, match="audio tracks"):
            validate_output(target, source_info)


def test_native_vfr_is_rejected_and_cfr_b_frames_are_allowed(tmp_path):
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("FFmpeg required for silent MP4 fixture")
    from runtime.serving.video_transform import validate_input
    cfr = tmp_path / "cfr.mp4"
    vfr = tmp_path / "vfr.mp4"
    common = ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i"]
    subprocess.run(common + ["testsrc2=size=64x48:rate=25", "-frames:v", "8", "-an",
                            "-c:v", "libx264", "-bf", "2", str(cfr)], check=True)
    assert validate_input({"video_path": str(cfr)})[-1] == 8
    subprocess.run(common + ["testsrc2=size=64x48:rate=100", "-frames:v", "4", "-an",
                            "-vf", "setpts='if(eq(N,0),0,if(eq(N,1),1,if(eq(N,2),2,12)))'",
                            "-fps_mode", "passthrough", "-video_track_timescale", "1000",
                            "-c:v", "libx264", str(vfr)], check=True)
    with pytest.raises(ValueError, match="constant frame rate"):
        validate_input({"video_path": str(vfr)})
