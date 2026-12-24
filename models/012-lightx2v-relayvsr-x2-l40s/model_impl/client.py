"""Native RelayVSR CLI adapter: one synchronous invocation per Task."""
import json
from contextlib import ExitStack
import os
import time
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from runtime.config.model_cache import command_argv, verify_cache
from runtime.serving.compiler_cache import compiler_workspace, emit
from runtime.utils.files import sha256_file
from runtime.tasks.task_identity import intent_digest
from runtime.serving.video_transform import mux_video, probe, validate_input, validate_output

ROOT = Path("/opt/LightX2V")
CONFIG = ROOT / "configs/relayvsr/relayvsr_x2.json"
UPSTREAM = "a013679eae617b47e5db207b253d8f018297e172"


def check_environment(spec):
    if not CONFIG.is_file() or not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        raise RuntimeError("RelayVSR runtime is missing its config or FFmpeg")


def cache_identity(spec, config, source_info, paths, fingerprint, env):
    """Probe the runtime actually used by the subprocess, not host metadata."""
    version = os.environ.get("MODEL_DEPLOY_VERSION")
    if not version or version == "manual":
        raise ValueError("Compiler cache needs a pinned deployment version")
    upstream = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                                       text=True, timeout=10).strip()
    if upstream != UPSTREAM or "@sha256:" not in spec["image"]:
        raise ValueError("Compiler cache needs pinned upstream source and image")
    command = (
        "import json,platform,torch,triton; "
        "print(json.dumps({'python':platform.python_version(),'torch':torch.__version__,"
        "'triton':triton.__version__,'cuda':torch.version.cuda,'arch':torch.cuda.get_device_capability(),"
        "'machine':platform.machine(),'libc':platform.libc_ver()}))"
    )
    runtime = json.loads(subprocess.check_output(["python", "-c", command], env=env,
                                                 text=True, timeout=35).strip().splitlines()[-1])
    gpu = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader,nounits"],
        text=True, timeout=10).strip()
    if spec["gpu"] not in gpu:
        raise ValueError("Unexpected compiler GPU")
    cpu = {}
    for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
        if not line.strip() and cpu:
            break
        key, _, value = line.partition(":")
        if key.strip() in {"model name", "flags"}:
            cpu[key.strip()] = value.strip()
    if "flags" not in cpu:
        raise ValueError("Compiler cache needs identified CPU ABI")
    runtime["compiler"] = subprocess.check_output(["gcc", "--version"], text=True, timeout=10).splitlines()[0]
    return {"format": "relayvsr-compiler-v1", "spec": intent_digest({k:v for k,v in spec.items() if k != "app_name"}),
            "deployment": version, "image": spec["image"], "upstream": upstream,
            "base_sha256": sha256_file(ROOT / "scripts/base/base.sh"), "runtime": runtime, "gpu": gpu,
            "cpu": cpu, "weights": fingerprint, "model_path": str(paths["model"]),
            "compile_config": config, "input_shape": [str(x) for x in source_info]}


class Client:
    def __init__(self, spec):
        self.spec = spec

    def validate_input(self, payload):
        return validate_input(payload)

    def generate(self, payload, *, timeout):
        source, target = Path(payload["video_path"]), Path(payload["output_path"])
        source_info = payload.get("_video_info") or self.validate_input(payload)
        paths, fingerprint = verify_cache(self.spec, phase="native_invocation")
        argv = command_argv(self.spec, paths)
        env = {**os.environ, "lightx2v_path": str(ROOT), "model_path": str(paths["model"]),
               "CUDA_VISIBLE_DEVICES": "0"}
        with ExitStack() as resources:
            work = Path(resources.enter_context(TemporaryDirectory(prefix="relayvsr-")))
            config = json.loads(CONFIG.read_text(encoding="utf-8"))
            config.update({key: payload[key] for key in ("clip_len", "queue_size", "encoder_threads")})
            mode = payload.get("execution_mode", "baseline")
            complete = None
            shell = 'source "$1/scripts/base/base.sh" && shift && exec "$@"'
            if mode != "baseline":
                config.update(warmup=False, use_compile=(mode == "cached"))
                identity = None
                if mode == "cached":
                    started = time.perf_counter()
                    try:
                        identity = cache_identity(self.spec, config, source_info, paths, fingerprint, env)
                        emit("identity", key=intent_digest(identity), seconds=time.perf_counter()-started)
                    except (OSError, ValueError, TypeError, KeyError, IndexError, subprocess.SubprocessError) as exc:
                        emit("identity", status="fallback", reason=type(exc).__name__)
                cache_env, complete = resources.enter_context(compiler_workspace(identity))
                env.update(cache_env)
                shell = ('source "$1/scripts/base/base.sh" && shift && '
                         'printf "RELAY_COMPILER_ENV %s %s %s FX=%s\n" '
                         '"$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR" "$CUDA_CACHE_PATH" '
                         '"$TORCHINDUCTOR_FX_GRAPH_CACHE" && exec "$@"')
            settings, raw = work / "config.json", work / "raw.mp4"
            settings.write_text(json.dumps(config), encoding="utf-8")
            argv.extend(["--config_json", str(settings), "--video_path", str(source),
                         "--save_result_path", str(raw)])
            subprocess.run(["bash", "-lc", shell,
                            "relayvsr", str(ROOT), *argv], cwd=str(ROOT), env=env,
                           timeout=max(1, timeout - 300), check=True)
            mux_video(source, raw, target)
            result = validate_output(target, source_info)
            if complete is not None:
                complete()
            return result


def build_client(spec):
    return Client(spec)
