"""Native RelayVSR CLI adapter: one synchronous invocation per Task."""
import json
import math
import os
import shutil
import subprocess
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory

from runtime.config.model_cache import command_argv, verify_cache
from runtime.utils.media import media_suffix

ROOT = Path("/opt/LightX2V")
CONFIG = ROOT / "configs/relayvsr/relayvsr_x2.json"


def check_environment(spec):
    if not CONFIG.is_file() or not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        raise RuntimeError("RelayVSR runtime is missing its config or FFmpeg")


def probe(path):
    info = json.loads(subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_streams",
         "-show_format", "-of", "json", str(path)],
        capture_output=True, text=True, check=True, timeout=60,
    ).stdout)
    stream = info["streams"][0]
    return (int(stream["width"]), int(stream["height"]),
            Fraction(stream["avg_frame_rate"]), float(info["format"]["duration"]))


class Client:
    def __init__(self, spec):
        self.spec = spec

    def validate_input(self, payload):
        source = Path(payload["video_path"])
        width, height, fps, seconds = probe(source)
        if not (0 < width <= 1920 and 0 < height <= 1080 and fps > 0 and math.isfinite(seconds) and seconds > 0):
            raise ValueError("RelayVSR requires a valid MP4 video up to 1920x1080")
        return width, height, fps, seconds

    def generate(self, payload, *, timeout):
        source, target = Path(payload["video_path"]), Path(payload["output_path"])
        width, height, fps, seconds = self.validate_input(payload)
        paths, _ = verify_cache(self.spec, phase="native_invocation")
        argv = command_argv(self.spec, paths)
        env = {**os.environ, "lightx2v_path": str(ROOT), "model_path": str(paths["model"]),
               "CUDA_VISIBLE_DEVICES": "0"}
        with TemporaryDirectory(prefix="relayvsr-") as directory:
            work = Path(directory)
            config = json.loads(CONFIG.read_text(encoding="utf-8"))
            config.update({key: payload[key] for key in ("clip_len", "queue_size", "encoder_threads")})
            settings, raw = work / "config.json", work / "raw.mp4"
            settings.write_text(json.dumps(config), encoding="utf-8")
            argv.extend(["--config_json", str(settings), "--video_path", str(source),
                         "--save_result_path", str(raw)])
            subprocess.run(["bash", "-lc", 'source "$1/scripts/base/base.sh" && shift && exec "$@"',
                            "relayvsr", str(ROOT), *argv], cwd=str(ROOT), env=env,
                           timeout=max(1, timeout - 300), check=True)
            if not raw.is_file() or not raw.stat().st_size:
                raise RuntimeError("RelayVSR produced no video")
            subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                            "-i", str(raw), "-i", str(source), "-map", "0:v:0",
                            "-map", "1:a?", "-c:v", "copy", "-c:a", "copy",
                            "-shortest", str(target)], check=True, timeout=300)
        with target.open("rb") as stream:
            media_suffix(stream.read(32), "video")
        out_w, out_h, out_fps, out_seconds = probe(target)
        if ((out_w, out_h) != (width * 2, height * 2)
                or abs(float(out_fps - fps)) > 0.01
                or not math.isfinite(out_seconds) or abs(out_seconds - seconds) > max(0.1, 2 / float(fps))):
            raise ValueError("RelayVSR output dimensions, FPS or duration differ from x2 contract")
        return target, "video/mp4"


def build_client(spec):
    return Client(spec)
