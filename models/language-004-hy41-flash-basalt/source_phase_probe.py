"""Opt-in ordinary native startup phase logs. CPU build by default; no debugger or public service."""
import base64
import collections
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import modal

ROOT=Path("/opt") if Path("/opt/runtime").is_dir() else Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from runtime.config.model_cache import verify_cache
from runtime.config.model_spec import validate
from runtime.serving.modal_setup import model_mounts

CONFIG=Path("/opt/hy41-phase-model.json")
if not CONFIG.is_file(): CONFIG=Path(__file__).with_name("source-diagnostic.json")
SPEC=validate(json.loads(CONFIG.read_text(encoding="utf8")))
MODE=os.environ.get("HY41_PHASE_DETAIL","0")
DETAIL=MODE in ("1","2")
SERIAL=MODE=="2"
PATCH_NAME="phase_markers_serial.py" if SERIAL else ("phase_markers_detail.py" if DETAIL else "phase_markers.py")
PATCH_REMOTE="/opt/hy41-"+PATCH_NAME
PATCH=Path(PATCH_REMOTE)
if not PATCH.is_file(): PATCH=Path(__file__).with_name(PATCH_NAME)
PIN="45e8a619fe1e4af994dc02286d91049dcde74857"
PACK="Hy4.1-flash-NVFP4.basalt"
PACK_SHA="42674d2f959a6d58eefc5b0c3e20f8ebad08a1a5c901623c761bf328befe44eb"
PACK_SIZE=158758767345
FINGERPRINT="9895908788e45965e8cd4943dc8380555ea75e996d50ac26046340b2d6ab41c0"
# Exact retained CPU precompile layer (same official 13.0.2 CMake settings).
BASE_IMAGE="im-maDRYGfrlI8ope283b2Mlk" if SERIAL else ("im-NhpffAgbMV7sY6BZ3pLtZR" if DETAIL else "im-Yl4H9xmCu5QRcKP77KYjka")
ENGINE="/opt/basalt/bin/basalt"
APPROVED=os.environ.get("HY41_PHASE_GPU_APPROVED")=="1"
app=modal.App("hy41-native-phase-" + ("serial-" if SERIAL else ("detail-" if DETAIL else "")) + ("gpu" if APPROVED else "cpu"))
patch_b85=base64.b64encode(PATCH.read_bytes().replace(b"\r\n",b"\n")).decode("ascii")
build_cmd=("set -e; cd /opt/basalt; "
           "test \"$(git rev-parse HEAD)\" = "+PIN+"; test -f build/CMakeCache.txt; "
           "printf %s "+patch_b85+" | base64 -d > "+PATCH_REMOTE+"; "
           "python "+PATCH_REMOTE+" /opt/basalt; git diff --check; git diff --stat; "
           "cmake --build build -j 4; test -x bin/basalt; bin/basalt --version")
if SERIAL:
    harness=Path(__file__).with_name("phase_cpu_metadata.cpp")
    if Path("/opt/phase_cpu_metadata.cpp").is_file():harness=Path("/opt/phase_cpu_metadata.cpp")
    code=base64.b64encode(harness.read_bytes().replace(b"\r\n",b"\n")).decode("ascii")
    build_cmd+="; printf %s "+code+" | base64 -d > /opt/phase_cpu_metadata.cpp; g++ -O3 -std=c++20 -Iinclude -Ibuild/generated /opt/phase_cpu_metadata.cpp build/libmodel_file.a build/libartifact.a build/libplatform.a -ldl -pthread -o /opt/phase_cpu_metadata"
image=(modal.Image.from_id(BASE_IMAGE)
       .run_commands(build_cmd)
       .run_commands("set -e; cd /opt/basalt; env -u UV_INDEX -u UV_INDEX_URL -u UV_EXTRA_INDEX_URL UV_PYTHON_DOWNLOADS=never uv sync --locked --default-index https://pypi.org/simple --python 3.12 --no-dev; .venv/bin/python -c 'from serve.config import build_parser'")
       .env({"PYTHONPATH":"/opt","PYTHONUNBUFFERED":"1","HF_HUB_OFFLINE":"1","TRANSFORMERS_OFFLINE":"1",**({"HY41_PHASE_DETAIL":MODE} if DETAIL else {})})
       .add_local_dir(str(ROOT/"runtime"),"/opt/runtime",copy=False,ignore=["**/__pycache__/**","**/*.pyc"])
       .add_local_file(str(CONFIG),"/opt/hy41-phase-model.json",copy=False))

def event(kind,**data):
    print(json.dumps({"event":kind,**data}),flush=True)

def shell(*argv,timeout=30,cwd="/opt/basalt"):
    p=subprocess.run(argv,cwd=cwd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=timeout)
    if p.returncode!=0: raise RuntimeError(f"{argv[0]} failed: {p.stdout[-4000:]}")
    return p.stdout.strip()

def native_argv(path):
    return [ENGINE,"--serve","--model",str(path),"--kv","fp16","--max-context","8192",
            "--spec","8","--suffix-draft","0","--ple-io","ram","--max-running","1","--gpu","0","--grammar","on"]

def run_native(argv,timeout,*,cwd=None,env=None):
    """Ordinary child stdout/stderr streaming, bounded process lifetime, no attach or inspection."""
    start=time.monotonic()
    lines=collections.deque(maxlen=600)
    ready=threading.Event()
    p=subprocess.Popen(argv,cwd=cwd,env=env,stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                       stderr=subprocess.STDOUT,text=True,encoding="utf8",errors="replace",bufsize=1)
    def relay():
        for raw in p.stdout:
            line=raw.rstrip("\r\n")
            lines.append(line)
            print(line,flush=True)
            if line.startswith("READY "):ready.set()
    thread=threading.Thread(target=relay,daemon=True);thread.start()
    timed_out=False
    try:
        while p.poll() is None and time.monotonic()-start<timeout:
            if ready.is_set():
                try:p.stdin.write("QUIT\n");p.stdin.flush()
                except OSError:pass
                break
            time.sleep(.05)
        if p.poll() is None:
            if ready.is_set():
                try:p.wait(timeout=5)
                except subprocess.TimeoutExpired:p.terminate()
            else:
                timed_out=True
                p.terminate()
        try:p.wait(timeout=4)
        except subprocess.TimeoutExpired:p.kill();p.wait(timeout=4)
    finally:
        if p.poll() is None:p.kill();p.wait(timeout=4)
        thread.join(timeout=2)
        if p.stdout:p.stdout.close()
        if p.stdin:p.stdin.close()
    report={"returncode":p.returncode,"ready":ready.is_set(),"timeout":timed_out,
            "seconds":round(time.monotonic()-start,3),"tail":list(lines)}
    event("NATIVE_PROCESS_RESULT",**report)
    return report

@app.function(image=image,volumes=model_mounts(SPEC),cpu=4,memory=8192,
              gpu=None,timeout=150,startup_timeout=300,max_containers=1,min_containers=0,
              buffer_containers=0,retries=0,single_use_containers=True,scaledown_window=2)
def cpu_check():
    paths,fp=verify_cache(SPEC,phase="cpu_preflight")
    assert fp==FINGERPRINT and (paths["model"]/PACK).stat().st_size==PACK_SIZE
    assert shell("git","rev-parse","HEAD")==PIN
    assert "release 13.0," in shell("nvcc","--version")
    flags=shell(ENGINE,"--list-flags")
    assert "--gpu" in flags and "--max-context" in flags
    pack_path=paths["model"]/PACK
    meta=shell("/opt/basalt/.venv/bin/python","-c","import sys,json; from tools.model_file import ModelFile; m=json.loads(ModelFile(sys.argv[1]).read('meta')); print(m['arch'])",str(pack_path))
    assert meta=="hy4flash",meta
    fixture=run_native(["/bin/sh","-c","printf '[hy41-phase] fixture.begin\\n'; exit 42"],5)
    assert fixture["returncode"]==42 and fixture["tail"]==["[hy41-phase] fixture.begin"]
    serial_result=None
    if SERIAL:
        serial_result=run_native(["/opt/phase_cpu_metadata",str(pack_path),"watchdog"],15)
        assert serial_result["returncode"]==0 and not serial_result["timeout"]
        tail=serial_result["tail"]
        assert tail.index("[hy41-serial] watchdog.first.complete") < tail.index("[hy41-serial] watchdog.wait.end") < tail.index("watchdog.end") < tail.index("[hy41-serial] meta.read.begin")
        assert tail.index("[hy41-serial] meta.parse.end") < tail.index("file.meta.end")
    result={"source_commit":PIN,"sha256":PACK_SHA,"fingerprint":fp,"binary_sha":shell("sha256sum",ENGINE).split()[0],
            "fixture_passed":True,"image_base":BASE_IMAGE,"elapsed_cpu_fixture":fixture["seconds"],"detail":DETAIL,"serial":SERIAL,"serial_fixture":serial_result}
    event("CPU_PHASE_READY",**result)
    return result

@app.function(image=image,volumes=model_mounts(SPEC),gpu="RTX-PRO-6000" if APPROVED else None,
              env={"HY41_PHASE_GPU_APPROVED":"1"} if APPROVED else {},
              cpu=8,memory=131072,timeout=90,startup_timeout=30,max_containers=1,min_containers=0,
              buffer_containers=0,retries=0,single_use_containers=True,scaledown_window=2)
def gpu_trace(prior):
    if not APPROVED:raise RuntimeError("one-shot phase GPU not authorized")
    assert prior["source_commit"]==PIN and prior["sha256"]==PACK_SHA and prior["fingerprint"]==FINGERPRINT and prior["fixture_passed"]
    assert prior.get("detail",False)==DETAIL and prior.get("serial",False)==SERIAL,"wrong phase variant receipt"
    if SERIAL:assert prior["serial_fixture"]["returncode"]==0 and not prior["serial_fixture"]["timeout"]
    assert shell("sha256sum",ENGINE).split()[0]==prior["binary_sha"],"phase binary changed"
    paths,fp=verify_cache(SPEC,phase="engine_start")
    assert fp==FINGERPRINT and (paths["model"]/PACK).stat().st_size==PACK_SIZE
    gpu=shell("nvidia-smi","--query-gpu=name,memory.total,driver_version,compute_cap","--format=csv,noheader")
    assert "PRO 6000" in gpu and "12.0" in gpu and len(gpu.splitlines())==1
    event("PHASE_GPU_START",gpu=gpu)
    env={**os.environ,"CUDA_DEVICE_ORDER":"PCI_BUS_ID","CUDA_VISIBLE_DEVICES":"0"}
    report=run_native(native_argv(paths["model"]/PACK),70,cwd="/opt/basalt",env=env)
    return {"gpu":gpu,"binary_sha":prior["binary_sha"],"fingerprint":fp,**report}

@app.local_entrypoint()
def main(stage:str="cpu",receipt:str=""):
    if stage=="cpu":
        result=cpu_check.remote()
    elif stage=="gpu":
        if not APPROVED:raise RuntimeError("one-shot phase GPU not authorized")
        prior=json.loads(Path(receipt).read_text(encoding="utf8"))
        result=gpu_trace.remote(prior)
    else:raise ValueError("stage must be cpu or gpu")
    print("APP_ID",app.app_id,flush=True)
    print("FINAL_RECEIPT",json.dumps(result),flush=True)
    if receipt:
        p=Path(receipt) if stage=="cpu" else Path(receipt).with_name("phase-gpu-result.json")
        p.write_text(json.dumps(result,indent=2),encoding="utf8")
