"""Named image references are immutable; publish is explicit and non-destructive."""
import json
import os
from pathlib import Path
import unittest
from unittest.mock import patch

from runtime.config.image_source import modal_image_id
from runtime.config.model_spec import validate
from runtime.serving.modal_setup import runtime_image
from tools.publish_named_image import execute, named_ids, plan

ROOT = Path(__file__).resolve().parents[1]
ID = "im-0123456789abcdefghijkl"
NAME = "flux-base-a1b2:v1"


class NamedImageTests(unittest.TestCase):
    def request(self):
        return plan(ID, NAME, "example", "main")

    def test_modal_source_is_immutable(self):
        self.assertEqual(modal_image_id("modal:" + ID), ID)
        self.assertIsNone(modal_image_id("debian_slim"))
        self.assertIsNone(modal_image_id("example/base@sha256:" + "e" * 64))
        spec = json.loads((ROOT / "models/image-006-flux-3-image-klein-vllm/model.json").read_text())
        spec.pop("python_version")
        self.assertEqual(validate({**spec, "image": "modal:" + ID})["image"], "modal:" + ID)
        for invalid in ["modal:latest", "modal:name:v1", "modal://im-123", "modal:im-123/other", "modal:"]:
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                validate({**spec, "image": invalid})

    def test_runtime_reuses_pinned_id_with_normal_runtime_layers(self):
        with (patch("runtime.serving.modal_setup.modal.Image.from_id") as existing,
              patch("runtime.serving.modal_setup.modal.Image.from_registry") as registry,
              patch("runtime.serving.modal_setup.modal.Image.debian_slim") as native):
            base = existing.return_value.entrypoint.return_value
            result = runtime_image("modal:" + ID, env={"HF_HOME": "/data"})
            existing.assert_called_once_with(ID)
            registry.assert_not_called()
            native.assert_not_called()
            base.uv_pip_install.assert_not_called()
            base.env.assert_called_once_with({"HF_HOME": "/data", "PYTHONPATH": "/opt"})
            self.assertIs(result, base.env.return_value.add_local_dir.return_value)

    def test_invalid_or_mutable_name_rejected(self):
        for invalid in ["foo", "foo:latest", "main/foo:v1", "foo:v", "foo:v1/other"]:
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                plan(ID, invalid, "example", "main")
        self.assertEqual(self.request()["status"], "plan")

    def test_cli_readback_uses_explicit_environment_and_exact_tag(self):
        rows = [{"tag": "main/" + NAME, "image_id": ID},
                {"tag": NAME + ".1", "image_id": "im-other"}]
        with patch("tools.publish_named_image.subprocess.check_output",
                   return_value=json.dumps(rows)) as cli:
            self.assertEqual(named_ids(self.request()), [ID])
            argv = cli.call_args.args[0]
            self.assertIn("--profile", argv)
            self.assertIn("example", argv)
            self.assertIn("main", argv)
            self.assertEqual(cli.call_args.kwargs["timeout"], 30)
        with patch("tools.publish_named_image.subprocess.check_output", return_value="{}"):
            with self.assertRaises(RuntimeError):
                named_ids(self.request())

    def test_publish_reads_before_and_after_and_never_builds(self):
        env = {"MODAL_PROFILE": "example", "MODAL_ENVIRONMENT": "main"}
        with (patch.dict(os.environ, env, clear=True),
              patch("tools.publish_named_image.named_ids", side_effect=[[], [ID]]) as listing,
              patch("modal.Image.from_id") as factory):
            response = execute(self.request())
            self.assertEqual(response["status"], "verified")
            self.assertEqual(response["image_source"], "modal:" + ID)
            self.assertEqual(listing.call_count, 2)
            factory.assert_called_once_with(ID)
            image = factory.return_value
            image.publish.assert_called_once_with(NAME, environment_name="main")
            image.build.assert_not_called()

    def test_existing_tag_and_mismatched_verify_refused(self):
        env = {"MODAL_PROFILE": "example", "MODAL_ENVIRONMENT": "main"}
        with (patch.dict(os.environ, env, clear=True),
              patch("tools.publish_named_image.named_ids", return_value=["im-other"]),
              patch("modal.Image.from_id") as factory):
            with self.assertRaises(RuntimeError):
                execute(self.request())
            with self.assertRaises(RuntimeError):
                execute(self.request(), verify_only=True)
            factory.assert_not_called()

    def test_missing_profile_or_credential_override_blocks_before_remote(self):
        with (patch.dict(os.environ, {"MODAL_PROFILE": "wrong", "MODAL_ENVIRONMENT": "main"}, clear=True),
              patch("tools.publish_named_image.named_ids") as listing):
            with self.assertRaises(ValueError):
                execute(self.request())
            listing.assert_not_called()
        with (patch.dict(os.environ, {"MODAL_PROFILE": "example", "MODAL_ENVIRONMENT": "main",
                                      "MODAL_TOKEN_ID": "fake"}, clear=True),
              patch("tools.publish_named_image.named_ids") as listing):
            with self.assertRaises(ValueError):
                execute(self.request())
            listing.assert_not_called()


if __name__ == "__main__":
    unittest.main()
