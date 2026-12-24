"""Inference execution, durable result publication and recovery."""
from contextlib import contextmanager, ExitStack
from tempfile import TemporaryDirectory
import hashlib
from os import PathLike
import time
from pathlib import Path
from typing import Protocol, runtime_checkable

from runtime.tasks.result_integrity import AUDIO_SUFFIXES, MEDIA_SUFFIXES, validate_media_record, verify_local_media
from runtime.utils.files import atomic_json, read_json, sha256_file
from runtime.utils.media import media_suffix
from runtime.utils.outputs import validate_path_component
from runtime.tasks.task_lifecycle import recovery_action, TERMINAL, SubmissionRejected
from runtime.telemetry.recorder import Recorder

from runtime.tasks.task_spec import prepare, execution_signature


@contextmanager
def inference_slot(lock, telemetry, timings=None):
    """Serialize engine admission, not input materialization or result publication."""
    if lock is None:
        yield
        return
    waiting = time.perf_counter()
    with telemetry.span("wait", reason="lock", operation="inference_slot"):
        lock.acquire()
    started = time.perf_counter()
    try:
        if timings is not None:
            timings["lock_wait_seconds"] = started - waiting
        yield
    finally:
        if timings is not None:
            timings["inference_slot_seconds"] = time.perf_counter() - started
        lock.release()


@runtime_checkable
class GenerationClient(Protocol):
    """Synchronous plugin port. Factories must not start the engine."""

    def generate(self, payload: dict, *, timeout: float) -> tuple[bytes | Path, str]: ...


def build_client(spec):
    """Default adapter. Model plugins can inject their own client factory."""
    from runtime.serving.inference_api import ImageGenerationClient, SGLangVideoClient

    port = spec.get("proxy_port", spec.get("port", 8000) + 1)
    url = f"http://127.0.0.1:{port}"
    if spec["kind"] == "image":
        output = spec.get("image_output_directory")
        return ImageGenerationClient(url, **({"output_directory": output} if output else {}))
    if spec["kind"] == "video":
        return SGLangVideoClient(url)
    raise ValueError(f"Missing inference adapter for {spec['kind']}")


def execute(spec, items, prefix, volume, cache_fingerprint="unverified", recorder=None,
            background_telemetry=False, ensure_engine=None, result_writer=None,
            inference_lock=None, timings=None, on_video_uncertain=None, *, client_factory=build_client):
    parts = prefix.split("/")
    for part in parts:
        validate_path_component(part)
    folder = Path("/data").joinpath(*parts)
    prepare_started = time.perf_counter()
    prepared = [(item, *prepare(spec, item)) for item in items]
    if not prepared or len({x[0]["id"].lower() for x in prepared}) != len(prepared):
        raise ValueError("Nonempty batch with unique IDs required")
    kind = spec["kind"]
    sync_video = spec["operation"] == "v2v"
    if kind not in {"image", "video", "audio"}:
        raise ValueError(f"Unsupported inference kind: {kind}")
    suffixes = AUDIO_SUFFIXES if kind == "audio" else MEDIA_SUFFIXES
    client = client_factory(spec)
    if (kind == "audio" or sync_video) and (not isinstance(client, GenerationClient) or not callable(client.generate)):
        raise TypeError("Native plugin requires generate()")
    preflight = getattr(client, "validate_payload", None)
    if callable(preflight):
        for _, payload, _ in prepared:
            preflight(payload)
    if result_writer is not None and len(prepared) != 1:
        raise ValueError("Deferred publication requires one formal item")
    if inference_lock is not None and len(prepared) != 1:
        raise ValueError("Pipelined inference requires one formal item")
    for item, payload, signature in prepared:
        context = item.get("_telemetry", {})
        telemetry = (recorder or Recorder()).bind(**{key: context[key] for key in ("task_id", "job_key") if key in context})
        started = time.perf_counter()
        commit_ms = {}
        if timings is not None:
            timings["checkpoint_commit_ms"] = commit_ms

        def commit_checkpoint(label):
            before = time.perf_counter()
            try:
                volume.commit()
            finally:
                commit_ms[label] = (time.perf_counter() - before) * 1000

        metadata = folder / (item["id"] + ".json")
        old = read_json(metadata) if metadata.exists() else {}
        if old.get("intent_hash") not in (None, signature):
            raise ValueError("Remote task signature changed")
        execution_hash = execution_signature(signature, cache_fingerprint)
        if old and old.get("execution_hash") != execution_hash:
            raise ValueError("Remote model cache changed")
        if old.get("status") in {"collecting", "completed"} and old.get("intent_hash") != signature:
            raise ValueError("Remote task signature missing or changed")
        if old.get("status") == "completed":
            validate_media_record(item, old, kind=kind)
            target = folder / old["file"]
            if not verify_local_media(target, old):
                raise ValueError("Remote result damaged")
            yield old
            continue
        if old.get("status") == "collecting":
            validate_media_record(item, old, kind=kind)
            target = folder / old["file"]
            if verify_local_media(target, old):
                old["status"] = "completed"
                atomic_json(metadata, old)
                volume.commit()
                yield old
                continue
        if not old and any((folder / (item["id"] + suffix)).exists() for suffix in suffixes):
            raise FileExistsError("Unverified remote media already exists")
        action = recovery_action(old)
        if action == "stop":
            raise RuntimeError("Remote task failed; create a new task to generate again")
        if action == "uncertain":
            raise RuntimeError("Uncertain submission; inspect remote metadata before creating a new task")
        with ExitStack() as resources:
            if sync_video:
                if action == "resume":
                    raise RuntimeError("Native video transforms cannot resume an engine job ID")
                from runtime.tasks.artifacts import read_video
                stage = Path(resources.enter_context(TemporaryDirectory(prefix="v2v-")))
                path = stage / "input.mp4"
                with telemetry.span("transfer", operation="read_video"):
                    read_video(payload.pop("video_artifact"), volume, path, Path("/data"))
                payload["video_path"] = str(path)
                folder.mkdir(parents=True, exist_ok=True)
                output_stage = Path(resources.enter_context(TemporaryDirectory(dir=folder, prefix=".v2v-")))
                payload["output_path"] = str(output_stage / "output.mp4")
                validate_input = getattr(client, "validate_input", None)
                if callable(validate_input):
                    payload["_video_info"] = validate_input(payload)
            source = None
            if action != "resume" and "image_artifact" in payload:
                from runtime.tasks.artifacts import read_image
                with telemetry.span("transfer", operation="read_edit_original"):
                    source = read_image(payload.pop("image_artifact"), volume, Path("/data"))
            if action != "resume" and any(key.endswith("_artifact") for key in payload):
                from runtime.tasks.artifacts import resolve_frames
                with telemetry.span("transfer", operation="read_frames"):
                    payload = resolve_frames(payload, volume, mount_root=Path("/data"))
            # Input bytes have been validated before entering the engine slot.
            # Do not publish submitting while waiting: a lost container must not
            # create an ambiguous checkpoint for a request never sent to the engine.
            if timings is not None:
                timings["input_prepare_seconds"] = time.perf_counter() - prepare_started
            with inference_slot(inference_lock, telemetry, timings):
                if result_writer is not None:
                    result_writer.check()
                # Existing verified results and uncertain submissions never start the engine.
                # Initialization failure must not leave a false submitting checkpoint.
                if ensure_engine is not None:
                    ensure_engine()
                if action == "resume":
                    job = old["job_id"]
                else:
                    # Persist before submit: a lost response never causes automatic resubmission.
                    atomic_json(metadata, {"status": "submitting", "intent_hash": signature, "execution_hash": execution_hash})
                    with telemetry.span("submit", operation="commit_submitting"):
                        commit_checkpoint("submitting")
                    # A previous publication can fail while this checkpoint is
                    # waiting for the shared commit lock. Do not send another POST
                    # after observing that failure.
                    if spec["kind"] == "video" and result_writer is not None:
                        try:
                            result_writer.check()
                        except RuntimeError:
                            atomic_json(metadata, {"status": "pending", "intent_hash": signature,
                                                   "execution_hash": execution_hash})
                            commit_checkpoint("not_submitted")
                            raise
                    try:
                        if kind in {"image", "audio"} or sync_video:
                            with telemetry.span("generate", operation=kind):
                                if source is not None:
                                    data, _ = client.edit(payload, source, timeout=spec.get("timeout", 3600))
                                else:
                                    data, _ = client.generate(payload, timeout=spec.get("timeout", 3600))
                        else:
                            with telemetry.span("generate", operation="video_submit") as fields:
                                job = client.submit(payload, timeout=spec.get("timeout", 3600))
                                fields["engine_job_id"] = job
                            atomic_json(metadata, {"status": "running", "intent_hash": signature, "execution_hash": execution_hash, "job_id": job})
                            commit_checkpoint("running")
                    except SubmissionRejected:
                        atomic_json(metadata, {"status": "pending", "intent_hash": signature, "execution_hash": execution_hash})
                        volume.commit()
                        raise
                    except BaseException:
                        # POST may have been accepted, including a failure to
                        # persist its returned job ID. Do not admit another job.
                        if kind in {"video", "audio"} and on_video_uncertain is not None:
                            on_video_uncertain()
                        raise
                if spec["kind"] == "video" and not sync_video:
                    telemetry = telemetry.bind(engine_job_id=str(job))
                    engine_terminal = False
                    def remember_failure(remote):
                        nonlocal engine_terminal
                        engine_terminal = remote.get("status") in TERMINAL
                        if engine_terminal and remote.get("status") != "completed":
                            record = read_json(metadata)
                            record["status"] = "failed"
                            atomic_json(metadata, record)
                            volume.commit()
                    try:
                        with telemetry.span("generate", operation="video_wait"):
                            client.wait(job, timeout=spec.get("timeout", 3600), poll=0.5, max_poll=2.0, on_status=remember_failure)
                    except BaseException:
                        if not engine_terminal and on_video_uncertain is not None:
                            on_video_uncertain()
                        raise
                    with telemetry.span("generate", operation="video_fetch"):
                        data = client.content(job)
            # The bounded writer must not introduce a new output-size restriction.
            if result_writer is not None:
                from runtime.serving.preview_batch import MAX_ORIGINAL
            if not sync_video and result_writer is not None and 0 < len(data) <= MAX_ORIGINAL:
                def write(blob):
                    from runtime.utils.files import atomic_write
                    suffix = media_suffix(blob, spec["kind"])
                    target = folder / (item["id"] + suffix)
                    with telemetry.span("save", operation="hash_media", bytes=len(blob)):
                        digest = hashlib.sha256(blob).hexdigest()
                    if target.exists() and sha256_file(target) != digest:
                        raise FileExistsError(f"Refusing overwrite: {target}")
                    row = {"id": item["id"], "file": target.name, "status": "collecting",
                           "bytes": len(blob), "sha256": digest,
                           "execution_seconds": time.perf_counter() - started,
                           "intent_hash": signature, "execution_hash": execution_hash}
                    if kind == "audio":
                        row["type"] = "audio"
                    if spec["kind"] == "video" and not sync_video:
                        row["job_id"] = job
                    if telemetry.writer is not None:
                        row["telemetry"] = telemetry.writer.reference()
                    with telemetry.span("save", operation="write_media", bytes=len(blob)):
                        atomic_json(metadata, row)
                        if not target.exists():
                            atomic_write(target, blob)
                    def finish():
                        # The media barrier has succeeded. Stage the optional
                        # telemetry manifest before the completed barrier so both
                        # are persisted by the same physical commit.
                        if spec["kind"] == "video":
                            stage_telemetry(telemetry, row)
                        row["status"] = "completed"
                        atomic_json(metadata, row)
                    return row, finish
                yield result_writer.enqueue_publication(data, write)
                continue
            if sync_video:
                if not isinstance(data, PathLike) or data != output_stage / "output.mp4":
                    raise ValueError("Native video transform must return its assigned output file")
                with data.open("rb") as stream:
                    suffix = media_suffix(stream.read(32), "video")
                size = data.stat().st_size
                digest = sha256_file(data)
            else:
                suffix = media_suffix(data, spec["kind"])
                size = len(data)
                digest = hashlib.sha256(data).hexdigest()
            target = folder / (item["id"] + suffix)
            if target.exists() and sha256_file(target) != digest:
                raise FileExistsError(f"Refusing overwrite: {target}")
            record = {"id": item["id"], "file": target.name, "status": "collecting", "bytes": size,
                      "execution_seconds": time.perf_counter() - started,
                      "intent_hash": signature, "execution_hash": execution_hash, "sha256": digest}
            if kind == "audio":
                record["type"] = "audio"
            if spec["kind"] == "video" and not sync_video:
                record["job_id"] = job
            if telemetry.writer is not None:
                record["telemetry"] = telemetry.writer.reference()
            with telemetry.span("save", bytes=size) as fields:
                fields["commit_ms"] = commit_ms
                atomic_json(metadata, record)
                if spec["kind"] != "video":
                    commit_checkpoint("collecting")
                from runtime.utils.files import atomic_write
                if not target.exists():
                    if sync_video:
                        from runtime.utils.files import replace_with_retry
                        replace_with_retry(data, target)
                    else:
                        atomic_write(target, data)
                if spec["kind"] == "video":
                    # Large-video fallback has the same media-before-receipt
                    # durability boundary as the bounded background writer.
                    commit_checkpoint("collecting")
                else:
                    record["status"] = "completed"
                    atomic_json(metadata, record)
                    commit_checkpoint("completed")
            if spec["kind"] == "video":
                stage_telemetry(telemetry, record)
                record["status"] = "completed"
                atomic_json(metadata, record)
                commit_checkpoint("completed")
            publish_telemetry(telemetry, metadata, record, volume, background=background_telemetry)
            yield record


def stage_telemetry(recorder, record):
    """Write a final manifest; its caller owns the next durable barrier."""
    if recorder.writer is None:
        return
    try:
        record["telemetry"] = recorder.writer.publish(record["telemetry"])
    except Exception as exc:
        record["telemetry_error"] = type(exc).__name__


def publish_telemetry(recorder, metadata, record, volume, *, background=False):
    """Optional metadata publication cannot turn successful generation into failure."""
    if recorder.writer is None or (record.get("telemetry") or {}).get("final"):
        return
    try:
        reference = record.get("telemetry") or recorder.writer.reference()
        if background:
            # Only the immutable manifest is written in the background. Never race
            # another job by rewriting generation metadata after releasing its lock.
            if not record.get("telemetry"):
                record["telemetry"] = reference
                atomic_json(metadata, record)
            recorder.writer.publish_async(reference, volume.commit)
            return
        record["telemetry"] = recorder.writer.publish(reference)
        atomic_json(metadata, record)
        volume.commit()
    except Exception as exc:
        record["telemetry_error"] = type(exc).__name__
