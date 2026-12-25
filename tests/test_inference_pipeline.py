"""Concurrency contracts for the formal image pipeline; no GPU or network."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import threading
from pathlib import Path
from unittest.mock import Mock, patch

import pytest

from orchestration.sdk import model_specs
from runtime.serving.inference_api import ImageGenerationClient, SGLangVideoClient
from runtime.serving.model_runtime import ModelRuntime
from runtime.serving.preview_batch import PreviewWriter, SerializedCommitVolume
from runtime.tasks import artifacts
from runtime.tasks.task_identity import intent_digest
from runtime.telemetry.recorder import Recorder
from runtime.utils import files
from tests.test_sdk_orchestration import PNG


PREFIX = "model-results/minimax-omni/test/pipeline"
TIMEOUT = 5


def make_runtime(root):
    runtime = ModelRuntime()
    runtime.spec = model_specs()["minimax-omni"]
    runtime.cache_fingerprint = "test-cache"
    runtime.volume = SerializedCommitVolume(Mock())
    runtime.batch_lock = threading.Lock()
    runtime.output_condition = threading.Condition()
    runtime.active_outputs = set()
    runtime.telemetry = Recorder()
    runtime._ensure_engine = Mock()
    runtime.monitor = object()
    runtime.resources = Mock()
    runtime.resources.snapshot.return_value = {}
    runtime.result_writer = PreviewWriter(runtime.volume, root, "", None, flush_interval=.01)
    return runtime


def run(runtime, item):
    return ModelRuntime.generate_one._get_raw_f()(
        runtime, item, PREFIX, runtime.cache_fingerprint, intent_digest(runtime.spec))


def mounted(root):
    return lambda *parts: root if parts == ("/data",) else Path(*parts)


def item(name):
    return {"id": name, "prompt": name, "seed": 1}


def metadata(root, name):
    return root / PREFIX / (name + ".json")


def test_next_edit_prefetches_and_infers_while_previous_publication_is_pending(tmp_path):
    runtime = make_runtime(tmp_path)
    first_gpu, release_gpu = threading.Event(), threading.Event()
    prefetched, second_gpu = threading.Event(), threading.Event()
    writing, release_write = threading.Event(), threading.Event()
    reference = {"path": "model-results/minimax-omni/prior/source.png",
                 "sha256": hashlib.sha256(PNG).hexdigest(), "size": len(PNG)}
    runtime.volume.volume.read_file.return_value = [PNG]
    read_image, atomic_write = artifacts.read_image, files.atomic_write

    def generate(payload, **kwargs):
        assert payload["prompt"] == "first"
        first_gpu.set()
        assert release_gpu.wait(TIMEOUT)
        return PNG, ".png"

    def prefetch(*args, **kwargs):
        blob = read_image(*args, **kwargs)
        prefetched.set()
        return blob

    def edit(payload, source, **kwargs):
        assert source == PNG
        assert "image_artifact" not in payload
        second_gpu.set()
        return PNG, ".png"

    def write(path, data):
        if path.name == "first.png":
            writing.set()
            assert release_write.wait(TIMEOUT)
        return atomic_write(path, data)

    try:
        with patch("runtime.serving.inference_execution.Path", side_effect=mounted(tmp_path)), \
             patch("runtime.serving.model_runtime.Path", side_effect=mounted(tmp_path)), \
             patch("modal.current_input_id", return_value="in-test"), \
             patch.object(ImageGenerationClient, "generate", side_effect=generate), \
             patch.object(ImageGenerationClient, "edit", side_effect=edit), \
             patch.object(artifacts, "read_image", side_effect=prefetch), \
             patch.object(files, "atomic_write", side_effect=write), \
             ThreadPoolExecutor(max_workers=2) as pool:
            try:
                first = pool.submit(run, runtime, item("first"))
                assert first_gpu.wait(TIMEOUT)
                second = pool.submit(run, runtime, {**item("second"), "operation": "i2i",
                                                    "image_artifact": reference})
                assert prefetched.wait(TIMEOUT)
                assert not second_gpu.is_set()
                assert not metadata(tmp_path, "second").exists()
                release_gpu.set()
                assert writing.wait(TIMEOUT)
                assert second_gpu.wait(TIMEOUT)
                assert not first.done()
                assert files.read_json(metadata(tmp_path, "first"))["status"] == "collecting"
                release_write.set()
                assert first.result(timeout=TIMEOUT)["status"] == "completed"
                assert second.result(timeout=TIMEOUT)["status"] == "completed"
            finally:
                release_gpu.set()
                release_write.set()
    finally:
        runtime.result_writer.close()
    assert runtime.active_outputs == set()


def test_duplicate_output_waits_for_durable_receipt_without_regeneration(tmp_path):
    runtime = make_runtime(tmp_path)
    writing, release_write, duplicate_waiting = (threading.Event() for _ in range(3))
    atomic_write = files.atomic_write
    wait_for = runtime.output_condition.wait_for

    def write(path, data):
        if path.name == "same.png":
            writing.set()
            assert release_write.wait(TIMEOUT)
        return atomic_write(path, data)

    def observe_wait(predicate):
        if not predicate():
            duplicate_waiting.set()
        return wait_for(predicate)

    try:
        with patch("runtime.serving.inference_execution.Path", side_effect=mounted(tmp_path)), \
             patch("runtime.serving.model_runtime.Path", side_effect=mounted(tmp_path)), \
             patch("modal.current_input_id", return_value="in-test"), \
             patch.object(ImageGenerationClient, "generate", return_value=(PNG, ".png")) as generate, \
             patch.object(files, "atomic_write", side_effect=write), \
             patch.object(runtime.output_condition, "wait_for", side_effect=observe_wait), \
             ThreadPoolExecutor(max_workers=2) as pool:
            try:
                first = pool.submit(run, runtime, item("same"))
                assert writing.wait(TIMEOUT)
                duplicate = pool.submit(run, runtime, item("same"))
                assert duplicate_waiting.wait(TIMEOUT)
                assert not duplicate.done()
                assert generate.call_count == 1
                release_write.set()
                a, b = first.result(timeout=TIMEOUT), duplicate.result(timeout=TIMEOUT)
                assert a["status"] == b["status"] == "completed"
                assert a["sha256"] == b["sha256"] == hashlib.sha256(PNG).hexdigest()
                generate.assert_called_once()
                with pytest.raises(ValueError, match="signature changed"):
                    run(runtime, {**item("same"), "prompt": "different"})
                generate.assert_called_once()
            finally:
                release_write.set()
    finally:
        runtime.result_writer.close()
    assert runtime.active_outputs == set()


def test_submission_checkpoint_failure_does_not_call_or_replay_engine(tmp_path):
    runtime = make_runtime(tmp_path)
    runtime.volume.volume.commit.side_effect = OSError("commit failed")
    try:
        with patch("runtime.serving.inference_execution.Path", side_effect=mounted(tmp_path)), \
             patch("runtime.serving.model_runtime.Path", side_effect=mounted(tmp_path)), \
             patch("modal.current_input_id", return_value="in-test"), \
             patch.object(ImageGenerationClient, "generate") as generate:
            with pytest.raises(OSError, match="commit failed"):
                run(runtime, item("first"))
            generate.assert_not_called()
            assert runtime.active_outputs == set()
            assert not runtime.batch_lock.locked()
            assert files.read_json(metadata(tmp_path, "first"))["status"] == "submitting"
            runtime.volume.volume.commit.side_effect = None
            with pytest.raises(RuntimeError, match="Uncertain submission"):
                run(runtime, item("first"))
            generate.assert_not_called()
    finally:
        runtime.result_writer.close()


def test_publication_failure_prevents_further_engine_admission(tmp_path):
    runtime = make_runtime(tmp_path)
    first = metadata(tmp_path, "first")

    def commit():
        if first.exists() and files.read_json(first)["status"] == "collecting":
            raise OSError("lost publication commit")

    runtime.volume.volume.commit.side_effect = commit
    try:
        with patch("runtime.serving.inference_execution.Path", side_effect=mounted(tmp_path)), \
             patch("runtime.serving.model_runtime.Path", side_effect=mounted(tmp_path)), \
             patch("modal.current_input_id", return_value="in-test"), \
             patch.object(ImageGenerationClient, "generate", return_value=(PNG, ".png")) as generate:
            with pytest.raises(RuntimeError, match="Publication uncertain"):
                run(runtime, item("first"))
            assert files.read_json(first)["status"] == "collecting"
            assert runtime.active_outputs == set()
            assert not runtime.batch_lock.locked()
            with pytest.raises(RuntimeError, match="Preview writer failed"):
                run(runtime, item("second"))
            assert not metadata(tmp_path, "second").exists()
            generate.assert_called_once()
    finally:
        with pytest.raises(RuntimeError, match="Preview writer failed"):
            runtime.result_writer.close()


def test_reference_failure_never_enters_engine_or_creates_submission(tmp_path):
    runtime = make_runtime(tmp_path)
    reference = {"path": "model-results/minimax-omni/prior/missing.png",
                 "sha256": hashlib.sha256(PNG).hexdigest(), "size": len(PNG)}
    runtime.volume.volume.read_file.side_effect = FileNotFoundError("source missing")
    try:
        with patch("runtime.serving.inference_execution.Path", side_effect=mounted(tmp_path)), \
             patch("runtime.serving.model_runtime.Path", side_effect=mounted(tmp_path)), \
             patch("modal.current_input_id", return_value="in-test"), \
             patch.object(ImageGenerationClient, "edit") as edit:
            with pytest.raises(FileNotFoundError, match="source missing"):
                run(runtime, {**item("edit"), "operation": "i2i", "image_artifact": reference})
            assert not metadata(tmp_path, "edit").exists()
            runtime.volume.volume.commit.assert_not_called()
            runtime._ensure_engine.assert_not_called()
            edit.assert_not_called()
            assert runtime.active_outputs == set()
            assert not runtime.batch_lock.locked()
    finally:
        runtime.result_writer.close()


def test_writer_health_is_rechecked_inside_engine_slot(tmp_path):
    runtime = make_runtime(tmp_path)
    try:
        with patch("runtime.serving.inference_execution.Path", side_effect=mounted(tmp_path)), \
             patch("runtime.serving.model_runtime.Path", side_effect=mounted(tmp_path)), \
             patch("modal.current_input_id", return_value="in-test"), \
             patch.object(runtime.result_writer, "check",
                          side_effect=[None, RuntimeError("writer failed after prefetch")]), \
             patch.object(ImageGenerationClient, "generate") as generate:
            with pytest.raises(RuntimeError, match="writer failed after prefetch"):
                run(runtime, item("first"))
            assert not metadata(tmp_path, "first").exists()
            runtime.volume.volume.commit.assert_not_called()
            runtime._ensure_engine.assert_not_called()
            generate.assert_not_called()
            assert runtime.active_outputs == set()
            assert not runtime.batch_lock.locked()
    finally:
        runtime.result_writer.close()


MP4 = b"\x00\x00\x00\x20ftyp" + b"v" * 64


@pytest.fixture
def video_runtime(tmp_path):
    runtime = make_runtime(tmp_path)
    runtime.spec = model_specs()["pika"]
    try:
        with patch("runtime.serving.inference_execution.Path", side_effect=mounted(tmp_path)), \
             patch("runtime.serving.model_runtime.Path", side_effect=mounted(tmp_path)), \
             patch("modal.current_input_id", return_value="in-video-test"), \
             patch.object(SGLangVideoClient, "submit", side_effect=lambda payload, **kw: payload["prompt"]) as submit, \
             patch.object(SGLangVideoClient, "wait", return_value={"status": "completed"}) as wait, \
             patch.object(SGLangVideoClient, "content", return_value=MP4) as content:
            yield runtime, submit, wait, content
    finally:
        if runtime.result_writer.error:
            with pytest.raises(RuntimeError, match="Preview writer failed"):
                runtime.result_writer.close()
        else:
            runtime.result_writer.close()


def test_video_overlaps_publication_without_concurrent_engine_jobs(tmp_path, video_runtime):
    runtime, submit, wait, content = video_runtime
    first_fetch, release_fetch = threading.Event(), threading.Event()
    writing, release_write, second_submit, second_waiting = (threading.Event() for _ in range(4))
    atomic_write = files.atomic_write
    lock = runtime.batch_lock
    class ObservedLock:
        def acquire(self):
            if lock.locked():
                second_waiting.set()
            return lock.acquire()
        def release(self):
            lock.release()
    runtime.batch_lock = ObservedLock()

    def fetch(job):
        if job == "first":
            first_fetch.set()
            assert release_fetch.wait(TIMEOUT)
        return MP4

    def submit_job(payload, **kwargs):
        if payload["prompt"] == "second":
            second_submit.set()
        return payload["prompt"]

    def write(path, data):
        if path.name == "first.mp4":
            writing.set()
            assert release_write.wait(TIMEOUT)
        return atomic_write(path, data)

    submit.side_effect = submit_job
    content.side_effect = fetch
    with patch.object(files, "atomic_write", side_effect=write), ThreadPoolExecutor(max_workers=2) as pool:
        try:
            first = pool.submit(run, runtime, item("first"))
            assert first_fetch.wait(TIMEOUT)
            second = pool.submit(run, runtime, item("second"))
            assert second_waiting.wait(TIMEOUT)
            assert not second_submit.is_set()
            release_fetch.set()
            assert writing.wait(TIMEOUT)
            assert second_submit.wait(TIMEOUT)
            assert not first.done()
            assert files.read_json(metadata(tmp_path, "first"))["status"] == "collecting"
            release_write.set()
            for future, job in ((first, "first"), (second, "second")):
                row = future.result(timeout=TIMEOUT)
                assert row["job_id"] == job
                assert row["status"] == "completed"
                assert row["sha256"] == hashlib.sha256(MP4).hexdigest()
            assert submit.call_count == 2
            assert runtime.active_outputs == set()
        finally:
            release_fetch.set()
            release_write.set()


def test_video_writer_backpressure_does_not_hold_engine_slot(tmp_path, video_runtime):
    runtime, submit, wait, content = video_runtime
    enqueue = runtime.result_writer.enqueue_publication
    first_enqueuing, release_enqueue, second_submitted = (threading.Event() for _ in range(3))

    def delayed_enqueue(blob, write):
        if not first_enqueuing.is_set():
            first_enqueuing.set()
            assert release_enqueue.wait(TIMEOUT)
        return enqueue(blob, write)

    def submit_job(payload, **kwargs):
        if payload["prompt"] == "second":
            second_submitted.set()
        return payload["prompt"]

    submit.side_effect = submit_job
    with patch.object(runtime.result_writer, "enqueue_publication", side_effect=delayed_enqueue), \
         ThreadPoolExecutor(max_workers=2) as pool:
        try:
            first = pool.submit(run, runtime, item("first"))
            assert first_enqueuing.wait(TIMEOUT)
            second = pool.submit(run, runtime, item("second"))
            assert second_submitted.wait(TIMEOUT)
            assert not first.done()
            release_enqueue.set()
            assert second.result(timeout=TIMEOUT)["status"] == "completed"
            assert first.result(timeout=TIMEOUT)["status"] == "completed"
        finally:
            release_enqueue.set()


@pytest.mark.parametrize("phase", ["submit", "running_commit", "wait"])
def test_uncertain_video_job_blocks_further_engine_admission(tmp_path, video_runtime, phase):
    runtime, submit, wait, content = video_runtime
    if phase == "submit":
        submit.side_effect = TimeoutError("lost POST")
    elif phase == "wait":
        wait.side_effect = TimeoutError("job may still be running")
    else:
        def commit():
            if files.read_json(metadata(tmp_path, "first"))["status"] == "running":
                raise OSError("job receipt commit failed")
        runtime.volume.volume.commit.side_effect = commit
    with pytest.raises((OSError, TimeoutError)):
        run(runtime, item("first"))
    runtime.volume.volume.commit.side_effect = None
    assert runtime.video_uncertain
    row = files.read_json(metadata(tmp_path, "first"))
    assert row["status"] == ("submitting" if phase == "submit" else "running")
    if phase != "submit":
        assert row["job_id"] == "first"
    with pytest.raises(RuntimeError, match="Video engine acceptance uncertain"):
        run(runtime, item("second"))
    assert not metadata(tmp_path, "second").exists()
    assert submit.call_count == 1
    content.assert_not_called()


def test_terminal_video_failure_does_not_poison_next_job(tmp_path, video_runtime):
    runtime, submit, wait, content = video_runtime
    def failed(job, **kwargs):
        if job == "first":
            kwargs["on_status"]({"status": "failed"})
            raise RuntimeError("engine failed")
        return {"status": "completed"}
    wait.side_effect = failed
    with pytest.raises(RuntimeError, match="engine failed"):
        run(runtime, item("first"))
    assert not getattr(runtime, "video_uncertain", False)
    assert files.read_json(metadata(tmp_path, "first"))["status"] == "failed"
    assert run(runtime, item("second"))["status"] == "completed"
    assert submit.call_count == 2


@pytest.mark.parametrize("phase", ["collecting", "completed"])
def test_video_writer_commit_failure_preserves_job_identity(tmp_path, video_runtime, phase):
    runtime, submit, wait, content = video_runtime
    first = metadata(tmp_path, "first")
    def commit():
        if first.exists() and files.read_json(first)["status"] == phase:
            raise OSError("publication commit lost")
    runtime.volume.volume.commit.side_effect = commit
    with pytest.raises(RuntimeError, match="Publication uncertain"):
        run(runtime, item("first"))
    row = files.read_json(first)
    assert row["job_id"] == "first"
    assert row["status"] == phase
    assert row["sha256"] == hashlib.sha256(MP4).hexdigest()
    assert (first.parent / "first.mp4").read_bytes() == MP4
    with pytest.raises(RuntimeError, match="Preview writer failed"):
        run(runtime, item("second"))
    submit.assert_called_once()


def test_oversized_video_retains_synchronous_fallback(tmp_path, video_runtime):
    runtime, submit, wait, content = video_runtime
    with patch("runtime.serving.preview_batch.MAX_ORIGINAL", len(MP4) - 1), \
         patch.object(runtime.result_writer, "enqueue_publication") as enqueue:
        result = run(runtime, item("large"))
    enqueue.assert_not_called()
    assert result["status"] == "completed"
    assert result["job_id"] == "large"
    assert runtime.volume.volume.commit.call_count == 4


def test_video_fetch_failure_resumes_original_job_without_new_post(tmp_path, video_runtime):
    runtime, submit, wait, content = video_runtime
    content.side_effect = [OSError("fetch failed"), MP4]
    with pytest.raises(OSError, match="fetch failed"):
        run(runtime, item("first"))
    assert not getattr(runtime, "video_uncertain", False)
    row = run(runtime, item("first"))
    assert row["job_id"] == "first" and row["status"] == "completed"
    submit.assert_called_once()


def test_video_publication_commits_media_before_completed_receipt(tmp_path, video_runtime):
    runtime, submit, wait, content = video_runtime
    observed = []
    first = metadata(tmp_path, "first")
    def commit():
        row = files.read_json(first)
        observed.append((row["status"], (first.parent / "first.mp4").exists()))
    runtime.volume.volume.commit.side_effect = commit
    row = run(runtime, item("first"))
    assert row["status"] == "completed"
    assert observed == [("submitting", False), ("running", False),
                        ("collecting", True), ("completed", True)]


def test_video_rechecks_writer_after_checkpoint_before_post(tmp_path, video_runtime):
    runtime, submit, wait, content = video_runtime
    with patch.object(runtime.result_writer, "check",
                      side_effect=[None, None, RuntimeError("writer failed while committing")]):
        with pytest.raises(RuntimeError, match="writer failed while committing"):
            run(runtime, item("first"))
    submit.assert_not_called()
    assert files.read_json(metadata(tmp_path, "first"))["status"] == "pending"
    assert not getattr(runtime, "video_uncertain", False)


def test_video_explicit_submit_rejection_allows_following_job(tmp_path, video_runtime):
    from runtime.tasks.task_lifecycle import SubmissionRejected
    runtime, submit, wait, content = video_runtime
    submit.side_effect = [SubmissionRejected("not forwarded"), "second"]
    with pytest.raises(SubmissionRejected):
        run(runtime, item("first"))
    assert files.read_json(metadata(tmp_path, "first"))["status"] == "pending"
    assert not getattr(runtime, "video_uncertain", False)
    assert run(runtime, item("second"))["status"] == "completed"
    assert submit.call_count == 2


@pytest.mark.parametrize("oversized", [False, True])
def test_video_telemetry_piggybacks_completed_commit(tmp_path, video_runtime, oversized):
    from runtime.telemetry.storage import Writer
    runtime, submit, wait, content = video_runtime
    writer = Writer(tmp_path / "telemetry", relative="telemetry")
    runtime.telemetry = Recorder(writer, task_id="task", job_key="job")
    first = metadata(tmp_path, "first")
    observed = []

    def commit():
        row = files.read_json(first)
        manifest = (tmp_path / row["telemetry"]["manifest_path"]
                    if row.get("telemetry") else None)
        observed.append((row["status"], bool(manifest and manifest.is_file())))
        if row["status"] in {"collecting", "completed"}:
            assert (first.parent / "first.mp4").read_bytes() == MP4
        if row["status"] == "completed":
            assert row["telemetry"]["final"]
            assert row["telemetry"]["complete"]
            stored = files.read_json(manifest)
            assert stored["final"] and stored["paths"]
            for shard in stored["paths"]:
                assert hashlib.sha256((tmp_path / shard["path"]).read_bytes()).hexdigest() == shard["sha256"]

    runtime.volume.volume.commit.side_effect = commit
    try:
        from runtime.serving.preview_batch import MAX_ORIGINAL
        with patch("runtime.serving.preview_batch.MAX_ORIGINAL", len(MP4) - 1 if oversized else MAX_ORIGINAL), \
             patch.object(writer, "publish_async", wraps=writer.publish_async) as publish_async:
            row = run(runtime, item("first"))
            publish_async.assert_not_called()
        assert row["status"] == "completed"
        assert observed == [("submitting", False), ("running", False),
                            ("collecting", False), ("completed", True)]
    finally:
        writer.close()


def test_optional_telemetry_failure_does_not_prevent_video_completion(tmp_path, video_runtime):
    from runtime.telemetry.storage import Writer
    runtime, submit, wait, content = video_runtime
    writer = Writer(tmp_path / "telemetry", relative="telemetry")
    runtime.telemetry = Recorder(writer)
    try:
        with patch.object(writer, "publish", side_effect=OSError("telemetry unavailable")), \
             patch.object(writer, "publish_async") as fallback:
            result = run(runtime, item("first"))
            assert result["status"] == "completed"
            assert result["telemetry_error"] == "OSError"
            fallback.assert_called_once()
        assert runtime.volume.volume.commit.call_count == 4
    finally:
        writer.close()


@pytest.mark.parametrize("oversized", [False, True])
@pytest.mark.parametrize("failure", [False, True])
def test_image_telemetry_shares_completed_commit(tmp_path, oversized, failure):
    from runtime.telemetry.storage import Writer
    from runtime.serving.preview_batch import MAX_ORIGINAL

    runtime = make_runtime(tmp_path)
    writer = Writer(tmp_path / "telemetry", relative="telemetry")
    runtime.telemetry = Recorder(writer, task_id="task", job_key="job")
    path = metadata(tmp_path, "first")
    observed = []

    def commit():
        row = files.read_json(path)
        observed.append(row["status"])
        if row["status"] != "submitting":
            assert path.with_suffix(".png").read_bytes() == PNG
        if row["status"] == "completed" and not failure:
            manifest = files.read_json(tmp_path / row["telemetry"]["manifest_path"])
            assert manifest["final"] and manifest["complete"] and manifest["paths"]

    runtime.volume.volume.commit.side_effect = commit
    try:
        with patch("runtime.serving.inference_execution.Path", side_effect=mounted(tmp_path)), \
             patch("runtime.serving.model_runtime.Path", side_effect=mounted(tmp_path)), \
             patch("modal.current_input_id", return_value="in-test"), \
             patch("runtime.serving.preview_batch.MAX_ORIGINAL", 1 if oversized else MAX_ORIGINAL), \
             patch.object(ImageGenerationClient, "generate", return_value=(PNG, ".png")), \
             patch.object(writer, "publish", wraps=writer.publish) as publish, \
             patch.object(writer, "publish_async") as fallback:
            if failure:
                publish.side_effect = OSError("unavailable")
            row = run(runtime, item("first"))
            assert row["status"] == "completed"
            assert observed == ["submitting", "collecting", "completed"]
            assert fallback.call_count == int(failure)
            if failure:
                assert row["telemetry_error"] == "OSError"
    finally:
        runtime.result_writer.close()
        writer.close()


def test_commit_window_only_waits_for_another_active_output(tmp_path):
    runtime = make_runtime(tmp_path)
    try:
        volume = SerializedCommitVolume(Mock(), can_coalesce=runtime._has_concurrent_outputs)
        volume.last_commit_seconds = 2
        with runtime._claim_output(PREFIX, "first"):
            assert volume._coalesce_window() == 0
            with runtime._claim_output(PREFIX, "second"):
                assert volume._coalesce_window() == .100
            assert volume._coalesce_window() == 0
    finally:
        runtime.result_writer.close()


def test_image_writer_failure_during_submit_barrier_blocks_post(tmp_path):
    runtime = make_runtime(tmp_path)
    path = metadata(tmp_path, "first")
    states = []

    def commit():
        states.append(files.read_json(path)["status"])
        if states[-1] == "submitting":
            with runtime.result_writer.cv:
                runtime.result_writer.error = OSError("previous publication failed")

    runtime.volume.volume.commit.side_effect = commit
    try:
        with patch("runtime.serving.inference_execution.Path", side_effect=mounted(tmp_path)), \
             patch("runtime.serving.model_runtime.Path", side_effect=mounted(tmp_path)), \
             patch("modal.current_input_id", return_value="in-test"), \
             patch.object(ImageGenerationClient, "generate") as generate:
            with pytest.raises(RuntimeError, match="Preview writer failed"):
                run(runtime, item("first"))
            generate.assert_not_called()
            assert states == ["submitting", "pending"]
            assert not runtime.active_outputs
    finally:
        with pytest.raises(RuntimeError, match="Preview writer failed"):
            runtime.result_writer.close()
