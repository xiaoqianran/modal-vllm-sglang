"""Offline checks for the opt-in Vidu acceptance helpers."""
import importlib.util
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
import wave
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

    def test_avatar_view_reuses_common_components(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            paths = {name: root / name for name in ("model", "common_model", "text_encoder", "video_vae", "wav2vec")}
            for path in paths.values():
                path.mkdir()
            (paths["common_model"] / "model_index.json").write_text("{}")
            (paths["common_model"] / "lightvae").mkdir()
            for entry in ("avatar-pro", "refiner", "audio_vae"):
                (paths["model"] / entry).mkdir()
            target = root / "view"
            target.mkdir()
            with patch.object(Path, "symlink_to") as link:
                benchmark.model_view(paths, target, avatar=True)
                self.assertEqual(link.call_count, 8)
                self.assertEqual(link.call_args_list[0].args[0], paths["common_model"] / "model_index.json")
                self.assertFalse((paths["model"] / "lightvae").exists())

    def test_avatar_fixture_validation(self):
        from PIL import Image
        portrait, speech = io.BytesIO(), io.BytesIO()
        Image.new("RGB", (64, 64)).save(portrait, format="PNG")
        with wave.open(speech, "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(48000)
            wav.writeframes(b"\x01\x00" * 144000)
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            media = benchmark.avatar_fixture(root, portrait.getvalue(), speech.getvalue())
            self.assertEqual(media["frames_requested"], 73)
            self.assertEqual(media["speech_duration_s"], 3)
            with self.assertRaises(ValueError):
                benchmark.avatar_fixture(root, portrait.getvalue(), b"bad")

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

    def test_avatar_av_contract(self):
        streams = [{"codec_type": "video", "width": 896, "height": 1184,
                    "avg_frame_rate": "24/1", "nb_frames": "73", "duration": "3.041667"},
                   {"codec_type": "audio", "duration": "3.041"}]
        with patch.object(benchmark, "run") as command:
            command.return_value.stdout = json.dumps({"streams": streams, "format": {"duration": "3.041667"}})
            self.assertTrue(benchmark.inspect_video(Path("x.mp4"), avatar=True)["audio"])
            streams[0]["nb_frames"] = "72"
            command.return_value.stdout = json.dumps({"streams": streams, "format": {"duration": "3.041667"}})
            with self.assertRaises(RuntimeError):
                benchmark.inspect_video(Path("x.mp4"), avatar=True)

    def test_reject_audio(self):
        with patch.object(benchmark, "run") as command:
            command.return_value.stdout = json.dumps({"streams": [
                {"codec_type": "video"}, {"codec_type": "audio"}]})
            with self.assertRaisesRegex(RuntimeError, "silent"):
                benchmark.inspect_video(Path("x.mp4"))


if __name__ == "__main__":
    unittest.main()
