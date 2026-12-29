"""Versioned dependency images fail closed and do not alter default deploy."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from runtime.serving import versioned_image as v
from tools.prepare_image import build_plan, scope
from runtime.serving.image_builder import build_image


ROOT = Path(__file__).resolve().parents[1]
SPEC = json.loads((ROOT / "models/image-006-flux-3-image-klein-vllm/model.json").read_text(encoding="utf-8"))


def receipt(spec=SPEC):
    return {"schema": 1, "status": "verified", "marker_verified": True,
            "recipe_id": v.recipe_identity(spec), "name": "engine-test:v1",
            "image_id": "im-test123", "image_source": "modal:im-test123",
            "profile": "example", "environment": "main"}


class VersionedImageTests(unittest.TestCase):
    def test_runtime_changes_do_not_invalidate_recipe(self):
        changed = {**SPEC, "model": "other/model", "revision": "new",
                   "env": {"HF_HOME": "/elsewhere"}, "app_name": "another"}
        self.assertEqual(v.recipe_identity(SPEC), v.recipe_identity(changed))

    def test_recipe_changes_invalidate(self):
        for change in ({"gpu": "B200"}, {"python_version": "3.13"},
                       {"build_commands": ["different"]}, {"uv_packages": ["different"]}):
            self.assertNotEqual(v.recipe_identity(SPEC), v.recipe_identity({**SPEC, **change}))
        # The lock-file hash is in the identity even when the manifest is unchanged.
        baseline = v.recipe_identity(SPEC)
        original = v.file_digest
        with patch.object(v, "file_digest", side_effect=lambda path:
                          "0" * 64 if path.parent.name == "locks" else original(path)):
            self.assertNotEqual(v.recipe_identity(SPEC), baseline)

    def test_mutable_sources_and_unpinned_python_rejected(self):
        with self.assertRaises(ValueError):
            v.recipe_identity({**SPEC, "image": "registry/engine:latest"})
        with self.assertRaises(ValueError):
            v.recipe_identity({**SPEC, "image": "debian_slim", "python_version": None})

    def test_receipt_fail_closed(self):
        for change in ({"recipe_id": "wrong"}, {"marker_verified": False},
                       {"image_source": "modal:latest"}, {"image_id": None}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                v.receipt_local(SPEC, {**receipt(), **change})
        with patch("tools.publish_named_image.execute", side_effect=RuntimeError("no tag")):
            with self.assertRaises(RuntimeError):
                v.receipt_remote(SPEC, receipt())

    def test_build_plan_and_dedicated_cache(self):
        request = build_plan(SPEC, profile="example", environment="main")
        self.assertFalse(request["gpu"])
        self.assertIsNone(request["cache_namespace"])
        with self.assertRaises(ValueError):
            build_plan(SPEC, profile="example", environment="main", cache_volume="model-store")
        first = v.cache_namespace(SPEC, request["recipe_id"])
        self.assertNotEqual(first, v.cache_namespace({**SPEC, "gpu": "B200"}, request["recipe_id"]))

    def test_scope_requires_explicit_profile(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(ValueError):
                scope("example", "main")

    def test_dependency_only_build(self):
        with patch("runtime.serving.modal_setup.runtime_image") as factory:
            v.dependency_image(SPEC)
            kwargs = factory.call_args.kwargs
            self.assertFalse(kwargs["attach_runtime_source"])
            self.assertEqual(kwargs["env"], {})
            self.assertIsNone(kwargs["build_command_cache"])
            self.assertIn(v.MARKER, factory.return_value.run_commands.call_args.args[0])

    def test_runtime_reuse_does_not_repeat_dependency_build(self):
        with (patch.dict(os.environ, {v.RECEIPT_ENV: "fixture.json"}, clear=True),
              patch.object(v, "read_receipt", return_value=receipt()),
              patch.object(v, "receipt_remote", return_value="modal:im-test123"),
              patch("runtime.serving.modal_setup.runtime_image") as build):
            build_image(SPEC, offline=True)
            build.assert_called_once()
            self.assertEqual(build.call_args.args, ("modal:im-test123",))
            self.assertEqual(build.call_args.kwargs["env"]["HF_HUB_OFFLINE"], "1")
            self.assertNotIn("commands", build.call_args.kwargs)
            self.assertNotIn("uv_packages", build.call_args.kwargs)

    def test_receipt_validation_failure_never_falls_back(self):
        with (patch.dict(os.environ, {v.RECEIPT_ENV: "fixture.json"}, clear=True),
              patch.object(v, "read_receipt", return_value=receipt()),
              patch.object(v, "receipt_remote", side_effect=ValueError("wrong scope")),
              patch("runtime.serving.modal_setup.runtime_image") as build):
            with self.assertRaises(ValueError):
                build_image(SPEC, offline=True)
            build.assert_not_called()

    def test_actual_cli_plan_and_deploy_dry_run(self):
        env = {k: w for k, w in os.environ.items() if k != v.RECEIPT_ENV}
        cmd = [sys.executable, "run.py"]
        response = json.loads(subprocess.check_output(cmd + [
            "image", "plan", "image-006", "--profile", "vllm", "--modal-profile", "example",
            "--environment", "main"], cwd=ROOT, env=env, text=True))
        self.assertEqual(response["recipe_id"], v.recipe_identity(SPEC))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "receipt.json"
            path.write_text(json.dumps(receipt()), encoding="utf-8")
            response = json.loads(subprocess.check_output(cmd + [
                "deploy", "image-006", "--profile", "vllm", "--image-receipt", str(path),
                "--dry-run"], cwd=ROOT, env=env, text=True))
            self.assertEqual(response["image_source"], "modal:im-test123")
            self.assertIn("deploy", response["command"])


if __name__ == "__main__":
    unittest.main()
