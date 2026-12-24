"""Tela SeedVR2 BF16 x2, using the existing pinned standalone CLI."""
from pathlib import Path
import shutil
import subprocess

from runtime.config.model_cache import command_argv, verify_cache
from runtime.serving.video_transform import probe, validate_input, validate_output


def check_environment(spec):
    if not shutil.which("tela") or not shutil.which("ffprobe") or not shutil.which("ffmpeg"):
        raise RuntimeError("Tela SeedVR2 binary or FFmpeg missing")


class Client:
    def __init__(self, spec):
        self.spec = spec

    def validate_input(self, payload):
        return validate_input(payload)

    def generate(self, payload, *, timeout):
        source_info = payload.get("_video_info") or self.validate_input(payload)
        paths, _ = verify_cache(self.spec, phase="native_invocation")
        target = Path(payload["output_path"])
        argv = command_argv(self.spec, paths)
        argv[2:2] = ["-i", payload["video_path"]]
        subprocess.run([*argv, "-o", str(target)], timeout=max(1, timeout - 100), check=True)
        return validate_output(target, source_info)


def build_client(spec):
    return Client(spec)
