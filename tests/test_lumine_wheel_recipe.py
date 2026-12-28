"""Offline guards for the explicit experimental SASH wheel recipe."""
import copy
import json
import unittest
from pathlib import Path

from runtime.serving.lumine_recipe import WHEELS, wheel_spec

ROOT = Path(__file__).resolve().parents[1]

class LumineRecipeTest(unittest.TestCase):
    def setUp(self):
        self.spec = json.loads((ROOT / "models/language-005-lumine2-sash/model.json").read_text())

    def test_preserves_identity_and_weights(self):
        original = copy.deepcopy(self.spec)
        selected = wheel_spec(self.spec)
        self.assertEqual(self.spec, original)
        for item in ("model", "revision", "image", "cache", "gpu", "app_name", "endpoint_label", "command"):
            self.assertEqual(selected[item], original[item])
        self.assertEqual(selected["build_commands"][:3], original["build_commands"][:3])
        self.assertNotIn("ATTENTION_BACKEND", selected["env"])

    def test_pins_before_install(self):
        selected = wheel_spec(self.spec)
        for index, (url, filename, digest) in enumerate(WHEELS, 4):
            command = selected["build_commands"][index]
            self.assertIn(url, command)
            self.assertIn(filename, command)
            self.assertIn(digest, command)
            self.assertLess(command.index("sha256sum -c -"), command.index("uv pip install"))
            self.assertIn("--no-deps", command)

    def test_refuses_source_pin_drift(self):
        self.spec["build_commands"][1] = "git checkout another-revision"
        with self.assertRaises(ValueError):
            wheel_spec(self.spec)

    def test_refuses_torch_pin_drift(self):
        self.spec["build_commands"][2] = self.spec["build_commands"][2].replace("2.12.0", "2.12.1")
        with self.assertRaises(ValueError):
            wheel_spec(self.spec)
