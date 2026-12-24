"""Native FlashVSR+ Turbo: same 2176px render and 2160px crop as standalone."""
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from runtime.config.model_cache import command_argv, verify_cache
from runtime.serving.video_transform import mux_video, probe, validate_input, validate_output

ROOT = Path("/opt/FlashVSR_Plus")


def check_environment(spec):
    if not (ROOT / "inference/run_stream.py").is_file() or not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        raise RuntimeError("FlashVSR+ runtime or FFmpeg missing")


def checkpoint_view(model):
    root = ROOT / "ckpts"
    root.mkdir(exist_ok=True)
    for name in ("turbo", "TCDecoder.ckpt"):
        path, source = root / name, (Path(model) / name).resolve()
        if path.is_symlink():
            if path.resolve() != source:
                raise RuntimeError(f"Unexpected checkpoint link: {path}")
        elif path.exists():
            raise RuntimeError(f"Unexpected checkpoint file: {path}")
        else:
            path.symlink_to(source, target_is_directory=source.is_dir())


class Client:
    def __init__(self, spec):
        self.spec = spec

    def validate_input(self, payload):
        # Current upstream command has a fixed 3840x2176 canvas, not arbitrary sizes.
        return validate_input(payload, exact_size=(1920, 1080))

    def generate(self, payload, *, timeout):
        source = Path(payload["video_path"])
        target = Path(payload["output_path"])
        source_info = payload.get("_video_info") or self.validate_input(payload)
        paths, _ = verify_cache(self.spec, phase="native_invocation")
        checkpoint_view(paths["model"])
        with TemporaryDirectory(prefix="flashvsr-") as directory:
            raw = Path(directory) / "raw.mp4"
            argv = command_argv(self.spec, paths)
            subprocess.run([*argv, "--input", str(source), "--output", str(raw),
                            "--decode-every", str(payload["decode_every"]),
                            "--tiny-decoder-mode", payload["decoder_parallel_mode"],
                            "--cache-offload-mode", payload["cache_offload_mode"]],
                           cwd=str(ROOT), timeout=max(1, timeout - 600), check=True)
            mux_video(source, raw, target, crop_4k=True, timeout=600)
        return validate_output(target, source_info)


def build_client(spec):
    return Client(spec)
