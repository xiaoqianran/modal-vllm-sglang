"""Offline checks for the opt-in Vidu acceptance helpers."""
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

source = Path(__file__).with_name("benchmark.py")
module = importlib.util.spec_from_file_location("vidu_benchmark", source)
benchmark = importlib.util.module_from_spec(module)
module.loader.exec_module(benchmark)


class AcceptanceTests(unittest.TestCase):
    def test_view_reuses_components(self):
        # Windows may not allow symlink creation without Developer Mode.
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            paths = {name: root / name for name in ("model", "text_encoder", "video_vae")}
            for path in paths.values():
                path.mkdir()
            (paths["model"] / "model_index.json").write_text("{}")
            for entry in ("editing-pro", "refiner", "lightvae"):
                (paths["model"] / entry).mkdir()
            target = root / "view"
            target.mkdir()
            with patch.object(Path, "symlink_to") as link:
                view = benchmark.model_view(paths, target)
                self.assertEqual(link.call_count, 6)
                self.assertEqual(view, target / "model")
                self.assertFalse((paths["model"] / "local").exists())

    def test_gpu_exact(self):
        with patch.object(benchmark, "run") as command:
            command.return_value.stdout = "NVIDIA B200, 12, 180000, 620.70.10\n"
            self.assertEqual(benchmark.gpu_sample()["used_mib"], 12)
            command.return_value.stdout += command.return_value.stdout
            with self.assertRaises(RuntimeError):
                benchmark.gpu_sample()
            command.return_value.stdout = "NVIDIA B200+, 12, 180000, 620.70.10\n"
            with self.assertRaises(RuntimeError):
                benchmark.gpu_sample()

    def test_perf_overrides_are_local(self):
        with patch.dict(os.environ, {"SGLANG_GIT_COMMIT": "old"}):
            env = benchmark.perf_environment(Path("logs"))
            self.assertEqual(env["SGLANG_GIT_COMMIT"], benchmark.SGLANG_COMMIT)
            self.assertEqual(env["SGLANG_PERF_LOG_DIR"], "logs")
            self.assertEqual(os.environ["SGLANG_GIT_COMMIT"], "old")

    def test_reject_audio(self):
        with patch.object(benchmark, "run") as command:
            command.return_value.stdout = json.dumps({"streams": [
                {"codec_type": "video"}, {"codec_type": "audio"}]})
            with self.assertRaisesRegex(RuntimeError, "silent"):
                benchmark.inspect_video(Path("x.mp4"))


if __name__ == "__main__":
    unittest.main()
