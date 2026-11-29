import unittest
from pathlib import Path

from runtime.config.model_cache import command_argv
from runtime.config.model_spec import ROOT, validate
from runtime.utils.files import read_json


class PikaGpuPolicyTests(unittest.TestCase):
    def test_gpu_specific_offload_and_disabled_warmup(self):
        for path in (ROOT / "models/002-pika-h3-flex").glob("model*.json"):
            spec = validate(read_json(path))
            for name, expected in [
                ("NVIDIA RTX PRO 6000 Blackwell Server Edition", "true"),
                ("NVIDIA B200", "false"), ("NVIDIA B200+", "false"),
                ("NVIDIA B300", "false"), ("NVIDIA H200", "true"),
                (None, "true"), ("NVIDIA B2000", "true"),
            ]:
                with self.subTest(config=path.name, gpu=name):
                    argv = command_argv(spec, {"model": Path("/data/model")}, gpu_name=name)
                    self.assertEqual(argv.count("--dit-cpu-offload"), 1)
                    self.assertEqual(argv[argv.index("--dit-cpu-offload") + 1], expected)
                    self.assertEqual(argv[argv.index("--warmup-mode") + 1], "off")
                    self.assertNotIn("--warmup-resolutions", argv)
                    self.assertEqual(spec["memory_snapshot"], "off")

    def test_invalid_override_is_rejected(self):
        spec = read_json(ROOT / "models/002-pika-h3-flex/model.json")
        spec["gpu_command_overrides"] = {"B200": {"--not-present": "false"}}
        with self.assertRaises(ValueError):
            validate(spec)
