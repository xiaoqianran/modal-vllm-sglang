"""One bounded private GPU acceptance of the signed official Basalt release."""
import hashlib
import json
import secrets
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
import urllib.error
import urllib.request
import collections

import modal

ROOT = Path("/opt") if Path("/opt/runtime").is_dir() else Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from runtime.config.model_cache import command_argv, verify_cache
from runtime.config.model_spec import validate
from runtime.serving.image_builder import build_image
from runtime.serving.modal_setup import model_mounts
from runtime.serving.engine_auth import auth_command
from runtime.serving.process_lifecycle import stop_process, wait_for_health

CONFIG = Path("/opt/hy41-release-model.json")
if not CONFIG.is_file():
    CONFIG = Path(__file__).with_name("model.json")
SPEC = validate(json.loads(CONFIG.read_text(encoding="utf8")))
APP = modal.App("hy41-basalt-v0120-gpu-acceptance")
IMAGE = build_image(SPEC, offline=True).add_local_file(str(CONFIG), "/opt/hy41-release-model.json", copy=False)
ENGINE = "/opt/basalt/bin/basalt"
COMMIT = "09a63c28966a905ba28752d74fd99a7ce970c961"
BINARY = "9bf8138d9216e973a76b739c3573ffb35cc3cf8d735a8dc83ed98833f53a20e5"
CACHE = "9895908788e45965e8cd4943dc8380555ea75e996d50ac26046340b2d6ab41c0"
PACK = "Hy4.1-flash-NVFP4.basalt"
SIZE = 158758767345
CPU_RECEIPT_SHA = "b725990e3312feeba0552b3d3f6598927114866d8d83d57fac315f1d0fe47bff"
MEMORY_MIB = 163840

def event(name, **data):
    print(json.dumps({"event":name, **data}, ensure_ascii=False), flush=True)

def shell(*args, timeout=30):
    p = subprocess.run(args, cwd="/opt/basalt", text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout)
    if p.returncode:
        raise RuntimeError(f"command failed rc={p.returncode}: {p.stdout[-1500:]} {p.stderr[-1500:]}")
    return p.stdout.strip()

def require_receipt(receipt):
    expected = {"commit":COMMIT, "signature_verified":True, "native_sha256":BINARY,
                "cache_fingerprint":CACHE,"pack_bytes":SIZE,"gpu":False}
    if any(receipt.get(k)!=v for k,v in expected.items()):
        raise ValueError("CPU receipt does not match exact release and cache")

def plan_argv(path):
    return [ENGINE,"--serve","--model",str(path),"--gpu","0","--kv","fp16",
            "--max-context","8192","--max-running","1","--spec","6","--suffix-draft","0","--ple-io","ram","--gpu-plan"]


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


@APP.function(image=IMAGE,volumes=model_mounts(SPEC),gpu="RTX-PRO-6000",
              cpu=8,memory=MEMORY_MIB,timeout=650,startup_timeout=120,
              min_containers=0,max_containers=1,buffer_containers=0,retries=0,
              single_use_containers=True,scaledown_window=2)
def accept(prior):
    require_receipt(prior)
    started=time.monotonic(); deadline=started+620
    result={"status":"failed","gpu":None,"memory_requested_mib":MEMORY_MIB,
            "version":shell(ENGINE,"--version"),"binary_sha":shell("sha256sum",ENGINE).split()[0]}
    assert result["binary_sha"]==BINARY
    paths,fp=verify_cache(SPEC,phase="release_gpu_acceptance")
    assert fp==CACHE and (paths["model"]/PACK).stat().st_size==SIZE
    result["cache_fingerprint"]=fp
    gpu=shell("nvidia-smi","--query-gpu=name,memory.total,driver_version,compute_cap","--format=csv,noheader")
    assert "PRO 6000" in gpu and "12.0" in gpu and len(gpu.splitlines())==1,gpu
    result["gpu"]=gpu
    event("GPU_START",gpu=gpu,fingerprint=fp,version=result["version"],memory_mib=MEMORY_MIB)
    samples=[]; stop=threading.Event()
    def monitor():
        while not stop.is_set():
            try:
                v=int(shell("nvidia-smi","--query-gpu=memory.used","--format=csv,noheader,nounits",timeout=4))
                samples.append((v,cgroup_memory()))
            except Exception: pass
            stop.wait(.5)
    worker=threading.Thread(target=monitor,daemon=True);worker.start()
    key=secrets.token_hex(24);owner=SimpleNamespace()
    argv=auth_command(command_argv(SPEC,paths),key,owner)
    argv[argv.index("--host")+1]="127.0.0.1"
    proc=reader=None; lines=collections.deque(maxlen=1000)
    try:
        host=host_environment()
        result["host_before"]=host
        event("HOST_PRECHECK",**host)
        p=subprocess.run(plan_argv(paths["model"]/PACK),cwd="/opt/basalt",stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,timeout=45)
        result["plan"]={"returncode":p.returncode,"stdout":p.stdout,"stderr":p.stderr}
        event("NATIVE_PLAN",**result["plan"])
        if p.returncode: raise RuntimeError("native GPU planner refused")
        plan=json.loads(p.stdout)
        memory=plan.get("memory",{})
        if memory.get("verdict") not in ("fits","ram"):
            raise RuntimeError(f"native GPU plan refused: {memory}")
        # Explicit guaranteed 160GiB covers the prior measured 137.22GiB estimate.
        # Honor kernel/cgroup headroom if exposed; never rely on an unlimited burst.
        limit=host.get("cg_memory_max") or host.get("cg_v1_limit")
        if limit and limit.isdigit() and int(limit)<MEMORY_MIB*2**20:
            raise RuntimeError("container memory limit below requested guaranteed capacity")
        load=time.monotonic()
        proc=subprocess.Popen(argv,cwd="/opt/basalt",stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
        def relay():
            for line in proc.stdout:
                line=line.replace(key,"[redacted]")
                lines.append(line.rstrip()); print(line,end="",flush=True)
        reader=threading.Thread(target=relay,daemon=True);reader.start()
        wait_for_health(proc,"http://127.0.0.1:8000/health",timeout=max(1,deadline-time.monotonic()-95),
                        interval=1,request_timeout=2,headers={"Authorization":"Bearer "+key},require_loaded=True)
        result["engine_ready_s"]=round(time.monotonic()-load,3)
        event("ENGINE_READY",seconds=result["engine_ready_s"])
        statuses={}
        for name,k in (("missing",None),("wrong","incorrect"),("correct",key)):
            with request("/v1/models",k) as resp:
                statuses[name]=resp.status
                if name=="correct" and resp.status==200: result["models"]=json.loads(resp.read())
        result["auth"]=statuses
        assert statuses=={"missing":401,"wrong":401,"correct":200},statuses
        cases=[("conversation","Explain why the sky is blue and why sunset is red in ordinary English. Use around 150 words.",300,{}),
               ("structured","Return only a JSON object with key numbers containing exactly the integers from 1 through 40 in increasing order.",280,{"response_format":{"type":"json_object"}}),
               ("prose","Write approximately 350 words of original expository prose about a quiet garden through four seasons. Develop concrete details and avoid repeating sentences.",600,{})]
        for name,prompt,limit,extra in cases:
            if time.monotonic()>deadline-20: raise TimeoutError("GPU workload budget reached")
            val=stream(key,prompt,limit,deadline,**extra)
            result[name]=val
            event("REQUEST_RESULT",kind=name,**val)
        assert len(result["conversation"]["answer"].split())>=40
        assert json.loads(result["structured"]["answer"]).get("numbers")==list(range(1,41))
        assert len(result["prose"]["answer"].split())>=120
        result["status"]="passed"
    except BaseException as exc:
        result["error"]=type(exc).__name__+": "+str(exc).replace(key,"[redacted]")
        event("FAILED",error=result["error"])
    finally:
        if proc is not None:
            stop_process(proc)
            result["server_returncode"]=proc.returncode
            if reader is not None: reader.join(timeout=2)
        result["server_log_tail"]=list(lines)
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
                if path.stat().st_size<=512*1024:
                    logs.append({"name":path.name,"text":path.read_text(encoding="utf8",errors="replace").replace(key,"[redacted]")})
            except OSError: pass
        result["engine_logs"]=logs
        event("GPU_RESULT",**{k:v for k,v in result.items() if k!="engine_logs"})
    return result

@APP.local_entrypoint()
def main(cpu_receipt:str, receipt:str, approved:bool=False):
    if not approved: raise ValueError("explicit one-shot GPU approval required")
    output=Path(receipt)
    if output.exists(): raise FileExistsError(output)
    raw=Path(cpu_receipt).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=CPU_RECEIPT_SHA: raise ValueError("unexpected CPU receipt hash")
    prior=json.loads(raw); require_receipt(prior)
    call=accept.spawn(prior)
    print("APP_ID",APP.app_id,"GPU_CALL",call.object_id,flush=True)
    result=call.get()
    output.write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding="utf8")
    print("RECEIPT",output,"status",result["status"],flush=True)
    if result["status"]!="passed": raise RuntimeError(result.get("error","GPU acceptance failed"))

