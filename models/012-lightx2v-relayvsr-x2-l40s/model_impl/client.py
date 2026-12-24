"""Native RelayVSR CLI adapter: one synchronous invocation per Task."""
import json
import os
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from runtime.config.model_cache import command_argv, verify_cache
from runtime.serving.video_transform import mux_video, probe, validate_input, validate_output

ROOT = Path("/opt/LightX2V")
CONFIG = ROOT / "configs/relayvsr/relayvsr_x2.json"


def check_environment(spec):
    if not CONFIG.is_file() or not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        raise RuntimeError("RelayVSR runtime is missing its config or FFmpeg")


class Client:
    def __init__(self, spec):
        self.spec = spec

    def validate_input(self, payload):
        return validate_input(payload)

    def generate(self, payload, *, timeout):
        source, target = Path(payload["video_path"]), Path(payload["output_path"])
        source_info = payload.get("_video_info") or self.validate_input(payload)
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
            mux_video(source, raw, target)
        return validate_output(target, source_info)


def build_client(spec):
    return Client(spec)
