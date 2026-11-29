import hashlib
import io
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from PIL import Image
from runtime.config.model_spec import validate
from runtime.serving.snapshot_warmup import warm_image_engine
from runtime.utils.files import read_json
from tools.run_image_batch import run_batch

SPEC = validate(read_json(Path(__file__).resolve().parents[1] / "models/005-minimax-h3-image-sglang/model.json"))


class ImageBatchTests(unittest.TestCase):
    def test_all_jobs_queued_before_any_collection_and_no_replay(self):
        items = [{"id": f"{i:03}", "prompt": "mountain lake", "seed": i} for i in range(3)]
        backend = Mock()
        backend.fingerprint.return_value = "cache"
        buffer = io.BytesIO()
        Image.new("RGB", (2, 2)).save(buffer, "PNG")
        data = buffer.getvalue()
        backend.volume.read_file.return_value = [data]
        backend.submit.side_effect = [f"call-{x['id']}" for x in items]
        def get_call(call_id):
            self.assertEqual(backend.submit.call_count, len(items))
            from runtime.tasks.task_spec import prepare, execution_signature
            item = next(x for x in items if call_id.endswith(x["id"]))
            sig = prepare(SPEC, item)[1]
            return SimpleNamespace(get=lambda: {
                "id": item["id"], "file": item["id"]+".png", "status": "completed",
                "intent_hash": sig, "execution_hash": execution_signature(sig, "cache"),
                "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data),
                "execution_seconds": 1.0})
        backend.modal.FunctionCall.from_id.side_effect = get_call
        with tempfile.TemporaryDirectory() as directory, patch("tools.run_image_batch.remote_record", return_value=None):
            result = run_batch(backend, SPEC, items, directory, "test-batch")
            self.assertEqual(result["status"], "completed")
            self.assertEqual(len(result["results"]), 3)
            with self.assertRaises(FileExistsError):
                run_batch(backend, SPEC, items, directory, "test-batch")
            self.assertEqual(backend.submit.call_count, 3)

    def test_versioned_cpu_probe_checks_exact_deployment(self):
        from tools.run_image_batch import require_deployment
        from runtime.serving.deployment_probe import probe_name
        from runtime.tasks.task_identity import intent_digest
        backend = Mock()
        backend.fingerprint.return_value = "cache"
        expected = intent_digest(["source", SPEC, "cache"])
        backend.modal.Function.from_name.return_value.remote.return_value = expected
        with patch("tools.run_image_batch.model_source_version", return_value="source"):
            self.assertEqual(require_deployment(backend, SPEC), expected)
            backend.modal.Function.from_name.assert_called_once_with(SPEC["app_name"], probe_name(expected))
            backend.modal.Function.from_name.return_value.remote.return_value = "old-version"
            with self.assertRaisesRegex(RuntimeError, "Deployment version mismatch"):
                require_deployment(backend, SPEC)

    def test_smoke_edit_reuses_cloud_artifact_without_inline_bytes(self):
        from tools.test_gpu_inference import smoke_item
        from runtime.tasks.task_spec import prepare
        original = {"prefix": "model-results/minimax/gpu-smoke/001/t2i-abc",
                    "file": "generate-01.png", "sha256": "a"*64, "bytes": 1234}
        item = smoke_item(SPEC, 1, original)
        self.assertEqual(item["operation"], "i2i")
        self.assertNotIn("image_base64", item)
        self.assertEqual(item["image_artifact"]["path"], original["prefix"] + "/" + original["file"])
        self.assertEqual(prepare(SPEC, item)[0]["image_artifact"], item["image_artifact"])

    def test_guarded_batch_records_timeout_without_resubmission(self):
        backend = Mock()
        backend.fingerprint.return_value = "cache"
        backend.submit.return_value = "fc-accepted"
        backend.modal.FunctionCall.from_id.return_value.get.side_effect = TimeoutError("wait expired")
        items = [{"id": "001", "prompt": "mountain lake", "seed": 1}]
        with tempfile.TemporaryDirectory() as directory, patch("tools.run_image_batch.remote_record", return_value=None):
            result = run_batch(backend, SPEC, items, directory, "test-timeout",
                               timeout=1, deployment_version="exact-version")
            self.assertEqual(result["status"], "incomplete")
            self.assertEqual(result["jobs"][0]["call_id"], "fc-accepted")
            self.assertEqual(result["jobs"][0]["status"], "collection_failed")
            backend.submit.assert_called_once()
            self.assertEqual(backend.submit.call_args.kwargs["deployment_version"], "exact-version")
            backend.modal.FunctionCall.from_id.return_value.get.assert_called_once_with(timeout=1)

    def test_invalid_media_never_published_as_verified_output(self):
        from runtime.tasks.task_spec import prepare, execution_signature
        item = {"id": "001", "prompt": "mountain lake", "seed": 1}
        signature = prepare(SPEC, item)[1]
        data = b"not an image"
        backend = Mock()
        backend.fingerprint.return_value = "cache"
        backend.submit.return_value = "fc-accepted"
        backend.volume.read_file.return_value = [data]
        backend.modal.FunctionCall.from_id.return_value.get.return_value = {
            "id": item["id"], "file": "001.png", "status": "completed",
            "intent_hash": signature, "execution_hash": execution_signature(signature, "cache"),
            "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data),
            "execution_seconds": 1.0}
        with tempfile.TemporaryDirectory() as directory, patch("tools.run_image_batch.remote_record", return_value=None):
            result = run_batch(backend, SPEC, [item], directory, "test-invalid")
            self.assertEqual(result["status"], "incomplete")
            self.assertFalse((Path(directory) / "001.png").exists())

    def test_warmup_uses_real_shape_and_allows_snapshot_off(self):
        self.assertEqual(SPEC["scaledown_window"], 60)
        with patch("runtime.serving.snapshot_warmup.ImageGenerationClient") as client:
            client.return_value.generate.return_value = (b"test", ".png")
            warm_image_engine(SPEC, timeout=100)
            payload = client.return_value.generate.call_args.args[0]
            self.assertEqual(payload["size"], "2048x1152")
            self.assertEqual(payload["num_inference_steps"], 6)
            self.assertEqual(client.return_value.generate.call_args.kwargs["timeout"], 100)
        self.assertEqual(validate({**SPEC, "memory_snapshot": "off"})["memory_snapshot"], "off")
        with self.assertRaisesRegex(ValueError, "snapshot_warmup"):
            validate({**SPEC, "snapshot_warmup": {"invalid": True}})



    def test_capture_calls_warmup_before_capture_identity(self):
        from runtime.serving.model_runtime import SnapshotModelRuntime
        instance = object.__new__(SnapshotModelRuntime)
        instance._load_spec = Mock(return_value=SPEC)
        with patch("runtime.serving.model_runtime.verify_cache", return_value=({}, "cache")), \
             patch("runtime.serving.model_runtime.command_argv", return_value=["engine"]), \
             patch("runtime.serving.model_runtime.subprocess.Popen"), \
             patch("runtime.serving.process_lifecycle.wait_for_health"), \
             patch("runtime.serving.snapshot_warmup.warm_image_engine") as warm:
            def check(*args, **kwargs):
                self.assertFalse(hasattr(instance, "snapshot_capture_id"))
            warm.side_effect = check
            # Modal wraps lifecycle hooks as partial functions; call the raw hook.
            hook = SnapshotModelRuntime.__dict__["capture_engine"]
            hook._get_raw_f()(instance)
            warm.assert_called_once()
            self.assertEqual(len(instance.snapshot_capture_id), 32)
