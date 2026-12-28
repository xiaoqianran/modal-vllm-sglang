from pathlib import Path
import sys, json, os, time
from runtime.config.model_spec import validate
from runtime.config.model_cache import verify_cache, command_argv
from runtime.serving.process_lifecycle import wait_for_health, stop_process

def acceptance():
    SPEC=validate(json.loads(Path("/opt/model.json").read_text(encoding="utf-8")))
    import base64, math, io, statistics, subprocess, threading, concurrent.futures, urllib.request, urllib.error, hashlib
    import torch
    from PIL import Image, ImageDraw
    from sash.protocol.action_validation import parse_output
    started = time.perf_counter()
    assert torch.cuda.device_count() == 1
    device = torch.cuda.get_device_properties(0)
    assert torch.cuda.get_device_capability() == (12, 0) and "PRO 6000" in device.name
    nvidia_cmd = ["nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.used", "--format=csv,noheader,nounits"]
    def nvidia():
        return subprocess.check_output(nvidia_cmd, text=True, timeout=10).strip().splitlines()[0]
    peak = [0]
    done = threading.Event()
    def sample():
        while not done.is_set():
            try:
                peak[0] = max(peak[0], int(nvidia().rsplit(",", 1)[1].strip()))
            except Exception:
                pass
            done.wait(0.25)
    monitor = threading.Thread(target=sample, daemon=True)
    print("GPU_ACTUAL", nvidia(), flush=True)
    monitor.start()
    report = {"gpu": device.name, "sm": [12,0], "memory_total_bytes": device.total_memory, "driver_info": nvidia(), "python": sys.version.split()[0], "torch": str(torch.__version__), "cuda_runtime": torch.version.cuda, "tests": {}}
    process = None
    base = f"http://127.0.0.1:{SPEC['port']}"
    def request(path, data=None, timeout=90):
        req = urllib.request.Request(base+path, data=json.dumps(data).encode() if data is not None else None, headers={"Content-Type":"application/json"})
        t = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=timeout) as res:
                content = res.read()
                return res.status, (time.perf_counter()-t)*1000, json.loads(content), dict(res.headers)
        except urllib.error.HTTPError as ex:
            return ex.code, (time.perf_counter()-t)*1000, json.loads(ex.read()), dict(ex.headers)
    def frame(i):
        # Original synthetic toy-room mock: floor/walls, moving red cube, crosshair. No captured desktop or private data.
        im = Image.new("RGB", (640, 384), "#b8dae5")
        d = ImageDraw.Draw(im)
        d.polygon([(0,384),(640,384),(480,170),(160,170)], fill="#c5b18c")
        d.polygon([(0,0),(160,170),(0,384)], fill="#879fa7")
        d.polygon([(640,0),(480,170),(640,384)], fill="#95adb4")
        for y in [205,245,310,375]:
            d.line([(0,y),(640,y)], fill="#b09a75",width=2)
        x = 285 + (i%6)*8
        d.rectangle((x,158,x+75,231),fill="#d33e47",outline="#8e2630",width=3)
        d.polygon([(x,158),(x+16,145),(x+91,145),(x+75,158)],fill="#f26464")
        d.polygon([(x+75,158),(x+91,145),(x+91,218),(x+75,231)],fill="#9c292f")
        d.line([(312,192),(328,192)],fill="white",width=2)
        d.line([(320,184),(320,200)],fill="white",width=2)
        d.text((14,14),"TOY GARDEN - synthetic benchmark",fill="#102032")
        raw=io.BytesIO(); im.save(raw, "JPEG",quality=90)
        return raw.getvalue()
    prompt_path = Path("/opt/lumine2/server/sash/assets/default_prompt.txt")
    template = prompt_path.read_text(encoding="utf-8")
    system = template.replace("<thinking_mode>","Adaptive Thinking").replace("<instruction>","Walk toward the red cube in this harmless toy room. Stop in front of it.")
    def payload(i, *, action_only=False, system_prompt=system):
        raw=frame(i)
        return {"model":"Lumine2", "messages":[{"role":"system","content":system_prompt},{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/jpeg;base64,"+base64.b64encode(raw).decode()}}],"observation_index":i}],"max_tokens":512,"stream":False,"action_only":action_only}
    def turn(i, action_only=False, system_prompt=system):
        status, elapsed, obj, headers=request("/v1/chat/completions",payload(i,action_only=action_only,system_prompt=system_prompt))
        rec={"index":i,"status":status,"ms":round(elapsed,3),"frame_sha256":hashlib.sha256(frame(i)).hexdigest(),"action_only":action_only}
        if status==200:
            reply=obj["choices"][0]["message"]["content"]
            thought, actions=parse_output(reply)  # official validator; never execute inputs
            rec.update(valid=True,reply=reply,thought_present=bool(thought),usage=obj.get("usage",{}))
            timing=next((v for k,v in headers.items() if k.lower()=="x-evaluation-timing"),None)
            if timing:
                rec["server_timing"]=json.loads(timing)
        else: rec.update(error=obj)
        print("TURN_RESULT",json.dumps(rec,ensure_ascii=True),flush=True)
        return rec
    try:
        a=time.perf_counter()
        subprocess.run([sys.executable,"-m","sash.check_install","--smoke"],check=True,timeout=420)
        report["official_kernel_smoke_seconds"]=round(time.perf_counter()-a,3)
        report["tests"]["official_kernel_smoke"]=True
        a=time.perf_counter()
        paths,fingerprint=verify_cache(SPEC,phase="engine_start")
        report["cache_fingerprint"]=fingerprint
        report["cache_seconds"]=round(time.perf_counter()-a,3)
        assert fingerprint=="a931ddf75b301b2ca34896ce971403676a9e694c84f6dcc26e53731c3c7cf6da"
        argv=command_argv(SPEC,paths)
        a=time.perf_counter()
        process=subprocess.Popen(argv)
        wait_for_health(process,base+"/health",timeout=SPEC["startup_timeout"]-60)
        report["engine_to_health_seconds"]=round(time.perf_counter()-a,3)
        _,_,health,_=request("/health")
        report["health_before"]=health
        print("HEALTH_READY",json.dumps(health,ensure_ascii=True),flush=True)
        assert health["status"]=="ok" and health["max_len"]==131072 and health["reasoning"] is True and health["tp_size"]==1
        first=turn(0)
        assert first.get("valid") and first["status"]==200
        report["first"]=first
        turns=[]
        # Native adaptive mode across one serial session; do not wait long enough for idle reset.
        for i in range(1,13):
            rec=turn(i)
            turns.append(rec)
            assert rec.get("valid") and rec["status"]==200
        report["warm_turns"]=turns
        report["warm_median_ms"]=statistics.median(t["ms"] for t in turns)
        report["warm_p95_ms"]=sorted(t["ms"] for t in turns)[math.ceil(len(turns)*.95)-1]
        _,_,post,_=request("/health")
        report["health_after_turns"]=post
        assert post["episode_turns"] >= 13
        # Two identical requests synchronized on a barrier; native session lock must reject overlap.
        barrier=threading.Barrier(2)
        def overlap(i):
            barrier.wait(timeout=5)
            return turn(i, action_only=True)
        with concurrent.futures.ThreadPoolExecutor(2) as pool:
            a,b=pool.submit(overlap,13),pool.submit(overlap,14)
            pair=[a.result(),b.result()]
        report["overlap"]=pair
        report["tests"]["overlap_409"]=sorted(x["status"] for x in pair)==[200,409]
        rstatus,_,reset,_=request("/reset",{})
        _,_,after,_=request("/health")
        report["reset"]={"status":rstatus,"result":reset,"health":after}
        assert rstatus==200 and after["episode_turns"]==0 and after["kv_seq"]==0
        report["tests"]["explicit_reset"]=True
        check=turn(15,action_only=True)
        assert check.get("valid") and not check["thought_present"]
        report["tests"]["instant_request"]=True
        changed=turn(16,system_prompt=system.replace("red cube","red square"))
        assert changed.get("valid")
        _,_,health_changed,_=request("/health")
        report["health_changed_system"]=health_changed
        report["tests"]["changed_system_reset"]=health_changed["episode_turns"]==1
        time.sleep(10.5)
        idle=turn(17,action_only=True,system_prompt=system.replace("red cube","red square"))
        assert idle.get("valid")
        _,_,health_idle,_=request("/health")
        report["health_after_idle"]=health_idle
        report["tests"]["idle_reset"]=health_idle["episode_turns"]==1
        report["tests"]["valid_warm_12"]=True
        report["ok"]=all(report["tests"].values())
    except Exception as e:
        import traceback
        report.update(ok=False,error=type(e).__name__+": "+str(e),traceback=traceback.format_exc())
    finally:
        if process is not None:
            stop_process(process)
        done.set()
        monitor.join(timeout=10)
        report["peak_memory_used_mib"]=peak[0]
        report["gpu_function_seconds"]=round(time.perf_counter()-started,3)
        log_path=Path("/tmp/lumine2-server.jsonl")
        if log_path.exists():
            records=[]
            for line in log_path.read_text(encoding="utf-8").splitlines():
                try:
                    item=json.loads(line)
                    if item.get("event") in ("startup","request","reset","error"):
                        records.append({k:v for k,v in item.items() if k in ("event","turn","source","total_ms","prefill_ms","decode_ms","preprocess_ms","n_generated","n_prefill_tok","kv_before","kv_after","_summary","gpu","model_path","max_len","exc_type","msg")})
                except ValueError:
                    pass
            report["native_events"]=records
        print("GPU_RESULT",json.dumps(report,ensure_ascii=True),flush=True)
    return json.dumps(report,ensure_ascii=True)
