"""One-shot private Basalt acceptance. No persistent endpoint, no automatic GPU retries."""
import base64
import collections
import json
import os
import secrets
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import modal

ROOT = Path("/opt") if Path("/opt/runtime").is_dir() else Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from runtime.config.model_cache import verify_cache, command_argv
from runtime.config.model_spec import validate
from runtime.serving.engine_auth import auth_command
from runtime.serving.image_builder import build_image
from runtime.serving.modal_setup import model_mounts
from runtime.serving.process_lifecycle import stop_process, wait_for_health

CONFIG = Path("/opt/hy41-model.json")
if not CONFIG.is_file():
    CONFIG = Path(__file__).with_name("source-diagnostic.json")
BASE_SPEC = validate(json.loads(CONFIG.read_text(encoding="utf-8")))
PROFILE = os.environ.get("HY41_CUDA_PROFILE","default")
CUDA1302_GPU_APPROVED = os.environ.get("HY41_CUDA_GPU_APPROVED")=="1"
STDIO=PROFILE=="stdio1302"
STDIO_IMAGE="im-xcmiGcv0IgQ130aSsPEOOs"
STDIO_BINARY_SHA="53b9c87547e0dfd3109a5a5f6523e69ed25b8d052fc635a0fe6d9443e11130c5"
STDIO_COMPARE_SHA="6f8936b1579de2e970df4633d2de30e186d30d42f4136e62e729ce50b31690df"
if PROFILE not in ("default","cuda1302","stdio1302"):
    raise ValueError("HY41_CUDA_PROFILE must be default, cuda1302, or stdio1302")
VARIANT = Path("/opt/hy41-cuda1302.json")
if not VARIANT.is_file():
    VARIANT = Path(__file__).with_name("cuda1302.json")
def acceptance_spec(base,profile,variant):
    if profile=="default": return base
    if profile not in ("cuda1302","stdio1302") or set(variant)!={"name","image","expected_cuda_release","cpu_only"}:
        raise ValueError("Unknown or invalid acceptance-only variant")
    if variant["name"]!="cuda1302" or variant["cpu_only"] is not True or variant["expected_cuda_release"]!="13.0":
        raise ValueError("CUDA13.0.2 variant must remain CPU-only")
    return validate({**base,"image":variant["image"],"env":{**base.get("env",{}),"HY41_CUDA_PROFILE":profile}})

SPEC = acceptance_spec(BASE_SPEC,PROFILE,json.loads(VARIANT.read_text(encoding="utf-8")) if PROFILE!="default" else {})
PACK = "Hy4.1-flash-NVFP4.basalt"
SIZE = 158758767345
SHA = "42674d2f959a6d58eefc5b0c3e20f8ebad08a1a5c901623c761bf328befe44eb"
COMMIT = "45e8a619fe1e4af994dc02286d91049dcde74857"
ENGINE = "/opt/basalt/bin/basalt"
app = modal.App("030-hy41-flash-basalt-" + (
    ("cuda1302-gpu-diagnostic" if CUDA1302_GPU_APPROVED else "cuda1302-cpu")
    if PROFILE=="cuda1302" else ("stdio1302-acceptance" if STDIO else "acceptance")))
probe_path = Path("/opt/hy41-cuda-probe.cu")
if not probe_path.is_file(): probe_path = Path(__file__).with_name("cuda_probe.cu")
probe_source = base64.b64encode(probe_path.read_bytes().replace(b"\r\n",b"\n")).decode("ascii")
probe_command = ("printf %s " + probe_source + " | base64 -d > /opt/hy41-cuda-probe.cu; "
                 "nvcc -O2 -arch=sm_120 -cudart=static /opt/hy41-cuda-probe.cu -o /opt/hy41-cuda-probe")
if STDIO:
    # Reuse the exact CPU-differential-verified image, no rebuild/redownload.
    image=(modal.Image.from_id(STDIO_IMAGE)
           .run_commands(SPEC["build_commands"][2].replace("; rm -rf build",""),
                         SPEC["build_commands"][3],probe_command)
           .env({"PYTHONPATH":"/opt","HY41_CUDA_PROFILE":PROFILE,"PYTHONUNBUFFERED":"1",
                 "HF_HUB_OFFLINE":"1","TRANSFORMERS_OFFLINE":"1"})
           .add_local_dir(str(ROOT/"runtime"),"/opt/runtime",copy=False,ignore=["**/__pycache__/**","**/*.pyc"])
           .add_local_file(str(CONFIG),"/opt/hy41-model.json",copy=False))
else:
    image=(build_image({**SPEC, "build_commands":[*SPEC["build_commands"],probe_command]},offline=True)
           .add_local_file(str(CONFIG),"/opt/hy41-model.json",copy=False))
if PROFILE!="default":
    image=image.add_local_file(str(VARIANT),"/opt/hy41-cuda1302.json",copy=False)
def event(event_name, **data):
    print(json.dumps({"event": event_name, **data}, ensure_ascii=False), flush=True)

def shell(*argv, timeout=30, cwd=None):
    completed = subprocess.run(argv, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=timeout, cwd=cwd)
    if completed.returncode:
        raise RuntimeError(f"CPU/native command failed: {completed.stdout[-6000:]}")
    return completed.stdout.strip()

def engine_probe():
    commit = shell("git","-C","/opt/basalt","rev-parse","HEAD")
    assert commit == COMMIT, commit
    libs = shell("ldd", ENGINE)
    missing = [line for line in libs.splitlines() if "not found" in line and "libcuda.so" not in line]
    assert not missing, missing
    version = shell(ENGINE,"--version")
    nvcc=shell("nvcc","--version")
    expected_release="13.0" if PROFILE!="default" else "13.4"
    assert "release "+expected_release+"," in nvcc,nvcc
    # The official Linux artifacts use static cudart and dynamically loaded
    # cuBLAS; verify the toolkit and its loader ABI without a GPU.
    import ctypes
    cuda_lib=Path("/usr/local/cuda/targets/x86_64-linux/lib")
    ctypes.CDLL(str(cuda_lib/"libcublasLt.so.13"), mode=ctypes.RTLD_GLOBAL)
    ctypes.CDLL(str(cuda_lib/"libcublas.so.13"))
    compiler=shell("g++","--version").splitlines()[0]
    assert "13." in compiler,compiler
    sections=shell("readelf","-W","-S",ENGINE)
    abi={"compiler":compiler,"glibc":shell("ldd","--version").splitlines()[0],
         "libs":libs,"cuBLAS_loadable":True,"source_profile":PROFILE,"base_image":STDIO_IMAGE if STDIO else SPEC["image"],
         "native_sha256":shell("sha256sum",ENGINE).split()[0],
         "native_symbol_table":".symtab" in sections,"native_debug_info":".debug_info" in sections,
         "python":shell("/opt/basalt/.venv/bin/python","--version")}
    if STDIO:
        assert abi["native_sha256"]==STDIO_BINARY_SHA
        assert Path("/opt/meminfo-original").is_file() and Path("/opt/meminfo-patched").is_file()
        abi["memory_stdio_comparison_sha256"]=STDIO_COMPARE_SHA
    assert Path("/opt/hy41-cuda-probe").is_file()
    shell("ldd","/opt/hy41-cuda-probe")
    helps = shell(ENGINE,"serve","--help") + "\n" + shell(ENGINE,"--list-flags")
    for flag in ("--max-context","--ple-io","--spec","--suffix-draft","--health-loading","--kv"):
        assert flag in helps or flag[2:] in helps.splitlines(), flag
    code = r"""import pathlib,tempfile,subprocess,sys,contextlib,io
from serve.engine.process import ProcessEngine
from serve.engine.errors import EngineStartError
with tempfile.TemporaryDirectory() as d:
    exe=pathlib.Path(d)/'fake-native'
    exe.write_text('#!/bin/sh\n>&2 echo "gpus: diagnostic-fixture"\nexit 42\n')
    exe.chmod(0o755)
    output=io.StringIO()
    try:
        with contextlib.redirect_stdout(output):
            ProcessEngine(str(exe),['--gpu','0'],log=str(pathlib.Path(d)/'engine.log'))
    except EngineStartError:
        pass
    else:
        raise RuntimeError('fixture incorrectly started')
    assert 'native startup exit: 42' in output.getvalue(),output.getvalue()
    assert 'native startup argv:' in output.getvalue(),output.getvalue()
    print(output.getvalue().strip())
"""
    diagnostic=shell("/opt/basalt/.venv/bin/python","-c",code,cwd="/opt/basalt",timeout=35)
    # Invoke the exact diagnostic wrapper with CPU-only stand-ins before requesting a GPU.
    fixture={}
    diagnostic_run(fixture,"cpu_fixture_ok",["/bin/sh","-c","printf fixture-ok"],5)
    try:
        diagnostic_run(fixture,"cpu_fixture_signal",["/bin/sh","-c","printf fixture-start; kill -TERM $$"],5)
    except RuntimeError:
        assert fixture["cpu_fixture_signal"]["signal"]=="SIGTERM"
        assert fixture["cpu_fixture_signal"]["stdout"]=="fixture-start"
    else:
        raise RuntimeError("CPU signal fixture was not detected")
    event("ENGINE_CPU_READY", version=version, commit=commit, native_failure_fixture=diagnostic, abi=abi,
          nvcc=shell("nvcc","--version"), uv=shell("uv","--version"))
    return {"source_commit":commit, "engine_version":version, "nvcc":shell("nvcc","--version"), "uv":shell("uv","--version"), "native_failure_fixture":diagnostic, "cuda_probe_compiled":True, "control_fixture_passed":True, "abi":abi, "cuda_profile":PROFILE}

def fingerprint_pack(prior):
    paths, fp = verify_cache(SPEC, phase="cpu_preflight")
    path = paths["model"] / PACK
    assert path.stat().st_size == SIZE
    assert prior["fingerprint"] == fp and prior["sha256"] == SHA and prior["bytes"] == SIZE, prior
    started=time.monotonic()
    # Use upstream model reader and native server parser without loading GPU weights.
    cmd = command_argv(SPEC, paths)
    code = """import json,sys
from tools.model_file import ModelFile
from serve.config import build_parser, model_settings
mf=ModelFile(sys.argv[1]); m=json.loads(mf.read('meta'))
draft=m.get('dfly2',{}); print(json.dumps({'architecture':m.get('architecture',m.get('arch')), 'meta_keys':sorted(m), 'sections':mf.names(),'draft':{k:draft.get(k) for k in ('logit_correction_rank','vocab_size')}}))
model_settings(build_parser(),sys.argv[2:])"""
    lines=shell("/opt/basalt/.venv/bin/python","-c",code,str(path),"--model",str(path),*cmd[3:],cwd="/opt/basalt",timeout=45)
    print(lines,flush=True)
    meta=json.loads(lines.splitlines()[0])
    assert meta["draft"]=={"logit_correction_rank":128,"vocab_size":120832},meta
    result={"fingerprint":fp,"sha256":SHA,"bytes":SIZE,"hash_seconds":prior["hash_seconds"],"native_preflight_seconds":round(time.monotonic()-started,3),
            "metadata":meta,**engine_probe()}
    event("CPU_PREFLIGHT_PASS",**result)
    return result

@app.function(image=image,cpu=2,memory=4096,timeout=120,startup_timeout=300,min_containers=0,
              max_containers=1,buffer_containers=0,retries=0,single_use_containers=True,scaledown_window=2)
def build_probe():
    return engine_probe()

@app.function(image=image,volumes=model_mounts(SPEC),cpu=4,memory=8192,timeout=1200,startup_timeout=300,
              min_containers=0,max_containers=1,buffer_containers=0,retries=0,single_use_containers=True,scaledown_window=2)
def preflight(prior):
    return fingerprint_pack(prior)

def request(path, key=None, body=None, timeout=30):
    headers={"Content-Type":"application/json"}
    if key: headers["Authorization"]="Bearer "+key
    req=urllib.request.Request("http://127.0.0.1:8000"+path,None if body is None else json.dumps(body).encode(),headers)
    try: return urllib.request.urlopen(req,timeout=timeout)
    except urllib.error.HTTPError as e: return e

def stream(key,prompt,limit,deadline,**kwargs):
    start=time.monotonic()
    body={"model":"hy4.1-flash","messages":[{"role":"user","content":prompt}],"max_tokens":limit,
          "temperature":0,"reasoning_effort":"none","stream":True,"stream_options":{"include_usage":True},**kwargs}
    parts=[]; reasoning=[]; first=last=usage=finish=None
    timeout=max(1,min(100,deadline-start))
    with request("/v1/chat/completions",key,body,timeout) as resp:
        if resp.status!=200: raise RuntimeError(f"HTTP {resp.status}: {resp.read().decode()[:500]}")
        for raw in resp:
            if time.monotonic()>deadline: raise TimeoutError("GPU budget reached")
            if not raw.startswith(b"data:"): continue
            payload=raw[5:].strip()
            if payload==b"[DONE]": break
            data=json.loads(payload)
            if data.get("usage"): usage=data["usage"]
            for choice in data.get("choices",[]):
                if choice.get("finish_reason"): finish=choice["finish_reason"]
                delta=choice.get("delta",{})
                a=delta.get("content") or ""; b=delta.get("reasoning_content") or delta.get("reasoning") or ""
                if a or b:
                    last=time.monotonic()
                    if first is None:first=last
                parts.append(a); reasoning.append(b)
    assert first is not None and usage and isinstance(usage.get("completion_tokens"),int), "Missing real token timing/usage"
    tokens=usage["completion_tokens"]
    return {"ttft_s":round(first-start,4),"total_s":round(time.monotonic()-start,4),"usage":usage,"finish_reason":finish,
            "decode_client_tok_s":round((tokens-1)/(last-first),3) if last>first else None,
            "answer":"".join(parts),"reasoning_chars":len("".join(reasoning))}

def read_text(path):
    try: return Path(path).read_text().strip()
    except OSError: return None

def cgroup_memory():
    for path in ("/sys/fs/cgroup/memory.current","/sys/fs/cgroup/memory/memory.usage_in_bytes"):
        value=read_text(path)
        try: return int(value)//2**20
        except (TypeError,ValueError): pass
    return None

def host_environment():
    from resource import getrlimit, RLIMIT_MEMLOCK
    return {"cpuinfo":(read_text("/proc/cpuinfo") or "").split("\n\n")[0],
            "meminfo":read_text("/proc/meminfo"),"self_cgroup":read_text("/proc/self/cgroup"),
            "cg_memory_current":read_text("/sys/fs/cgroup/memory.current"),
            "cg_memory_max":read_text("/sys/fs/cgroup/memory.max"),
            "cg_v1_usage":read_text("/sys/fs/cgroup/memory/memory.usage_in_bytes"),
            "cg_v1_limit":read_text("/sys/fs/cgroup/memory/memory.limit_in_bytes"),
            "memory_events_before":read_text("/sys/fs/cgroup/memory.events"),
            "memlock_limit":getrlimit(RLIMIT_MEMLOCK)}

def diagnostic_run(result,name,argv,timeout):
    t=time.monotonic()
    event("PROBE_START",name=name,argv=argv,timeout=timeout)
    try:
        p=subprocess.run(argv,cwd="/opt/basalt",stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,timeout=timeout)
        import signal
        rc=p.returncode
        try: sig=signal.Signals(-rc).name if rc<0 else None
        except ValueError: sig=f"signal {-rc}"
        report={"argv":argv,"returncode":rc,"signal":sig,"stdout":p.stdout,"stderr":p.stderr,
                "seconds":round(time.monotonic()-t,3)}
    except subprocess.TimeoutExpired as e:
        def decoded(x):return x.decode(errors="replace") if isinstance(x,bytes) else (x or "")
        report={"argv":argv,"timeout":True,"stdout":decoded(e.stdout),"stderr":decoded(e.stderr),"seconds":round(time.monotonic()-t,3)}
    result[name]=report
    event("PROBE_RESULT",name=name,**report)
    if report.get("returncode") != 0: raise RuntimeError(f"{name} failed ({report.get('returncode')}, {report.get('signal')})")
    return report

def plan_native_argv(path):
    return [ENGINE,"--serve","--model",str(path),"--gpu","0","--kv","fp16",
            "--max-context","8192","--max-running","1","--spec","8","--suffix-draft","0","--ple-io","ram","--gpu-plan"]


def require_gpu_permission(pre):
    if PROFILE=="default": return
    if not CUDA1302_GPU_APPROVED:
        raise RuntimeError("CUDA13.0.2 acceptance profile is CPU-only without explicit one-shot approval")
    abi=pre.get("abi",{})
    expected_base=STDIO_IMAGE if STDIO else SPEC["image"]
    expected_binary=STDIO_BINARY_SHA if STDIO else "9f9684be887c93c20216d123ba69517a69df90022d5011f90362ba350ec30cf4"
    if pre.get("cuda_profile")!=PROFILE or abi.get("base_image")!=expected_base or abi.get("native_sha256")!=expected_binary:
        raise ValueError("Use the exact CUDA13.0.2 CPU-verified binary receipt")
    if STDIO and abi.get("memory_stdio_comparison_sha256")!=STDIO_COMPARE_SHA:
        raise ValueError("Use the verified stdio differential receipt")

@app.function(image=image,volumes=model_mounts(SPEC),
              gpu=None if PROFILE!="default" and not CUDA1302_GPU_APPROVED else "RTX-PRO-6000",
              env={"HY41_CUDA_GPU_APPROVED":"1"} if PROFILE!="default" and CUDA1302_GPU_APPROVED else {},
              cpu=8,memory=131072,
              timeout=570,startup_timeout=30,min_containers=0,max_containers=1,buffer_containers=0,
              retries=0,single_use_containers=True,scaledown_window=2)
def gpu_test(pre):
    require_gpu_permission(pre)
    started=time.monotonic(); deadline=started+550
    if PROFILE!="default":
        assert shell("sha256sum",ENGINE).split()[0]==pre["abi"]["native_sha256"],"CUDA13.0.2 native binary changed"
    assert pre["sha256"]==SHA and pre["source_commit"]==COMMIT
    assert "native startup exit: 42" in pre["native_failure_fixture"] and pre.get("cuda_probe_compiled") is True and pre.get("control_fixture_passed") is True, "Run fresh CPU diagnostics first"
    paths,fp=verify_cache(SPEC,phase="engine_start")
    assert fp==pre["fingerprint"] and (paths["model"]/PACK).stat().st_size==SIZE
    gpu=shell("nvidia-smi","--query-gpu=name,memory.total,driver_version,compute_cap","--format=csv,noheader")
    assert "PRO 6000" in gpu and "12.0" in gpu and len(gpu.splitlines())==1,gpu
    event("GPU_START",gpu=gpu,fingerprint=fp)
    samples=[]; stop=threading.Event()
    def monitor():
        while not stop.is_set():
            try:
                v=int(shell("nvidia-smi","--query-gpu=memory.used","--format=csv,noheader,nounits",timeout=4))
                samples.append((v,cgroup_memory()))
            except Exception: pass
            stop.wait(.5)
    worker=threading.Thread(target=monitor,daemon=True);worker.start()
    key=secrets.token_hex(24); owner=SimpleNamespace()
    argv=auth_command(command_argv(SPEC, paths),key,owner)
    argv[argv.index("--host")+1]="127.0.0.1"
    proc=None; reader=None; server_lines=collections.deque(maxlen=300); result={"gpu":gpu,"fingerprint":fp, "server_argv":command_argv(SPEC, paths)}
    try:
        result["host_before"]=host_environment()
        event("HOST_PRECHECK",**result["host_before"])
        probe=diagnostic_run(result,"cuda_context_probe",["/opt/hy41-cuda-probe"],20)
        assert "CUDA_PROBE_PASS" in probe["stdout"],"CUDA probe did not finish"
        planned=diagnostic_run(result,"native_gpu_plan",plan_native_argv(paths["model"]/PACK),30)
        result["memory_plan"]=json.loads(planned["stdout"])
        memory=result["memory_plan"].get("memory")
        if not memory or memory.get("verdict") not in ("fits","ram"):
            raise RuntimeError(f"Native plan refused or incomplete: {memory}")
        event("NATIVE_MEMORY_PLAN",**memory)
        load_start=time.monotonic()
        proc=subprocess.Popen(argv,cwd="/opt/basalt", stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        def relay_server():
            for line in proc.stdout:
                server_lines.append(line.rstrip())
                print(line, end="", flush=True)
        reader=threading.Thread(target=relay_server,daemon=True); reader.start()
        wait_for_health(proc, "http://127.0.0.1:8000/health", timeout=max(1,deadline-time.monotonic()-90), interval=1, request_timeout=2, headers={"Authorization":"Bearer "+key}, require_loaded=True)
        result["engine_ready_s"]=round(time.monotonic()-load_start,3)
        event("ENGINE_READY",seconds=result["engine_ready_s"])
        statuses={}
        for name,k in (("missing",None),("wrong","incorrect"),("correct",key)):
            with request("/v1/models",k) as r:
                statuses[name]=r.status
                if name=="correct" and r.status==200: result["models"]=json.loads(r.read())
        assert statuses=={"missing":401,"wrong":401,"correct":200},statuses
        result["auth"]=statuses
        cases=[
          ("conversation","Explain why the sky appears blue and why the colors change at sunset, in clear ordinary English. Use around 150 words.",300,{}),
          ("structured","Return only a JSON object with key numbers containing exactly the integers from 1 through 40 in increasing order.",280,{"response_format":{"type":"json_object"}}),
          ("prose","Write approximately 350 words of original expository prose about a quiet garden through four seasons. Develop concrete details and avoid repeating sentences.",600,{})]
        for name,prompt,limit,extra in cases:
            if time.monotonic()>deadline-20: break
            val=stream(key,prompt,limit,deadline,**extra)
            result[name]=val
            event("REQUEST_RESULT",kind=name,**val)
        assert all(k in result for k,_,_,_ in cases),"Incomplete bounded workload"
        assert len(result["conversation"]["answer"].split())>=40
        obj=json.loads(result["structured"]["answer"])
        assert obj.get("numbers")==list(range(1,41)),obj
        assert len(result["prose"]["answer"].split())>=120
        result["status"]="passed"
    except BaseException as exc:
        result.update(status="failed",error=type(exc).__name__+": "+str(exc))
        event("FAILED",error=result["error"])
    finally:
        if proc is not None:
            stop_process(proc)
            result["server_returncode"]=proc.returncode
            if reader is not None: reader.join(timeout=2)
            result["server_log_tail"]=list(server_lines)
        if getattr(owner,"_api_key_file",None): Path(owner._api_key_file).unlink(missing_ok=True)
        stop.set();worker.join(timeout=6)
        result["peak_vram_mib"]=max((v for v,_ in samples),default=None)
        result["peak_cgroup_ram_mib"]=max((m for _,m in samples if m is not None),default=None)
        result["samples"]=len(samples)
        result["memory_events_after"]=read_text("/sys/fs/cgroup/memory.events")
        result["remote_total_s"]=round(time.monotonic()-started,3)
        logs=[]
        for path in (Path.home()/".cache"/"basalt").rglob("*.log"):
            try:
                if path.stat().st_size>512*1024: continue
                logs.append({"name":path.name,"text":path.read_text(encoding="utf8",errors="replace")})
            except OSError: pass
        result["engine_logs"]=logs
        event("GPU_RESULT",**{k:v for k,v in result.items() if k!="engine_logs"})
    return result

@app.local_entrypoint()
def main(stage:str="build", receipt:str="", cache_receipt:str=""):
    if stage=="build":
        x=build_probe.remote()
    elif stage=="preflight":
        assert receipt and cache_receipt,"Pass --receipt and prior --cache-receipt"
        prior=json.loads(Path(cache_receipt).read_text(encoding="utf8"))
        x=preflight.remote(prior)
    elif stage=="gpu":
        if PROFILE!="default" and not CUDA1302_GPU_APPROVED: raise RuntimeError("CUDA13.0.2 acceptance profile is CPU-only without explicit one-shot approval")
        assert receipt,"Pass exact prior CPU receipt"
        prior=json.loads(Path(receipt).read_text(encoding="utf8"))
        require_gpu_permission(prior)
        assert prior["sha256"]==SHA and prior["source_commit"]==COMMIT
        assert "native startup exit: 42" in prior["native_failure_fixture"] and prior.get("cuda_probe_compiled") is True and prior.get("control_fixture_passed") is True, "Run fresh CPU diagnostics first"
        call=gpu_test.spawn(prior); print("GPU_CALL",call.object_id,flush=True)
        x=call.get()
    else: raise ValueError("stage must be build, preflight or gpu")
    print("APP_ID",app.app_id,flush=True)
    print("FINAL_RECEIPT",json.dumps({k:v for k,v in x.items() if k!="engine_logs"},ensure_ascii=False),flush=True)
    if receipt:
        out=Path(receipt) if stage!="gpu" else Path(receipt).with_name("gpu-diagnostic-result.json")
        out.write_text(json.dumps(x,indent=2,ensure_ascii=False),encoding="utf8")
