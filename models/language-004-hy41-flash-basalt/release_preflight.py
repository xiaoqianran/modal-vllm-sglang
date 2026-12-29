"""Official v0.12.0 CPU-only dependency and cached-pack preflight."""
import json
import subprocess
import sys
import time
from pathlib import Path

import modal

ROOT = Path("/opt") if Path("/opt/runtime").is_dir() else Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from runtime.config.model_cache import command_argv, verify_cache
from runtime.config.model_spec import validate
from runtime.serving.image_builder import build_image
from runtime.serving.modal_setup import model_mounts

CONFIG = Path("/opt/hy41-release-model.json")
if not CONFIG.is_file():
    CONFIG = Path(__file__).with_name("model.json")
SPEC = validate(json.loads(CONFIG.read_text(encoding="utf-8")))
APP = modal.App("hy41-basalt-v0120-cpu-preflight")
IMAGE = build_image(SPEC, offline=True).add_local_file(str(CONFIG), "/opt/hy41-release-model.json", copy=False)
ENGINE = "/opt/basalt/bin/basalt"
COMMIT = "09a63c28966a905ba28752d74fd99a7ce970c961"
PACK = "Hy4.1-flash-NVFP4.basalt"
SIZE = 158758767345


def run(*args):
    return subprocess.check_output(args, text=True, stderr=subprocess.STDOUT,
                                   cwd="/opt/basalt", timeout=60).strip()


@APP.function(image=IMAGE, volumes=model_mounts(SPEC), cpu=2, memory=4096,
              timeout=180, startup_timeout=300, min_containers=0, max_containers=1,
              buffer_containers=0, retries=0, single_use_containers=True, scaledown_window=2)
def check():
    import ctypes
    import os
    started = time.monotonic()
    version = run(ENGINE, "--version")
    assert "v0.12.0" in version, version
    manifest = json.loads(Path("/opt/basalt/release.json").read_text())
    assert manifest["commit"] == COMMIT
    run("minisign", "-Vm", "release.json", "-P",
        "RWRhA2IaIZdjqpYwsI09d0kn79OedZqql6BE0BIpxuM49IRvLdET+a65")
    missing = [line for line in run("ldd", ENGINE).splitlines() if "not found" in line]
    assert not missing, missing
    ctypes.CDLL("libcublasLt.so.13", mode=ctypes.RTLD_GLOBAL)
    ctypes.CDLL("libcublas.so.13")
    flags = set(run(ENGINE, "--list-flags").split())
    assert {"--gpu", "--kv", "--max-context", "--spec", "--ple-io", "--gpu-plan"} <= flags
    print("RELEASE_CPU_READY", json.dumps({"version": version, "commit": COMMIT,
          "signature_verified": True, "cublas_loadable": True,
          "native_sha256": run("sha256sum", ENGINE).split()[0]}), flush=True)
    paths, fp = verify_cache(SPEC, phase="release_cpu_preflight")
    model = paths["model"] / PACK
    assert model.stat().st_size == SIZE
    argv = command_argv(SPEC, paths)
    code = """import json,sys
from tools.model_file import ModelFile
from serve.config import build_parser,model_settings
from serve.doctor import environment_problems
mf=ModelFile(sys.argv[1]); m=json.loads(mf.read('meta')); d=m.get('dfly2',{})
model_settings(build_parser(),sys.argv[2:])
problems=environment_problems(); assert not problems,problems
print(json.dumps({'architecture':m.get('architecture',m.get('arch')), 'draft':{k:d.get(k) for k in ('logit_correction_rank','vocab_size')},'server_settings':True,'python_doctor':True}))
"""
    result = json.loads(run("/opt/basalt/.venv/bin/python", "-c", code, str(model),
                            "--model", str(model), *argv[3:]).splitlines()[-1])
    assert result["architecture"] == "hy4flash", result
    assert result["draft"] == {"logit_correction_rank":128,"vocab_size":120832}, result
    return {**result, "version":version, "commit":COMMIT, "signature_verified":True,
            "native_sha256":run("sha256sum",ENGINE).split()[0], "cache_fingerprint":fp,
            "pack_bytes":SIZE, "pack_full_sha_recomputed":False,
            "seconds":round(time.monotonic()-started,3), "gpu":False}


@APP.local_entrypoint()
def main(receipt: str):
    p = Path(receipt)
    if p.exists():
        raise FileExistsError(p)
    call = check.spawn()
    print("APP_ID", APP.app_id, "CPU_CALL", call.object_id, flush=True)
    result = call.get()
    print("RECEIPT",json.dumps(result),flush=True)
    p.write_text(json.dumps(result,indent=2),encoding="utf8")
