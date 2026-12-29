"""Real native SASH session acceptance; synthetic frames only, never execute actions."""
import asyncio
import base64
import concurrent.futures
import hashlib
import io
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import threading
import time
from urllib.parse import urlsplit

import httpx
import modal
from PIL import Image, ImageDraw

UPSTREAM = Path(os.environ["LUMINE_UPSTREAM_DIR"])
PIN = "0faaf2ad8dc688fd5b193726e64d4433900103c0"
assert subprocess.check_output(["git","-C",str(UPSTREAM),"rev-parse","HEAD"],text=True).strip()==PIN
sys.path.insert(0,str(UPSTREAM/"server"))
from sash.protocol.action_validation import parse_output

APP_NAME = ("lumine2-sash-sessioned-snapshot-acceptance"
            if os.environ.get("LUMINE_GPU_SNAPSHOT_EXPERIMENT") == "1"
            else "lumine2-sash-sessioned-overlap-acceptance"
            if os.environ.get("LUMINE_NATIVE_OVERLAP_PROBE") == "1"
            else "lumine2-sash-sessioned-experiment")


def frame(i):
    # Keep the exact synthetic geometry/encoding from the original direct benchmark.
    im = Image.new("RGB", (640, 384), "#b8dae5")
    d = ImageDraw.Draw(im)
    d.polygon([(0,384),(640,384),(480,170),(160,170)], fill="#c5b18c")
    d.polygon([(0,0),(160,170),(0,384)], fill="#879fa7")
    d.polygon([(640,0),(480,170),(640,384)], fill="#95adb4")
    for y in [205,245,310,375]:
        d.line([(0,y),(640,y)], fill="#b09a75",width=2)
    x=285+(i%6)*8
    d.rectangle((x,158,x+75,231),fill="#d33e47",outline="#8e2630",width=3)
    d.polygon([(x,158),(x+16,145),(x+91,145),(x+75,158)],fill="#f26464")
    d.polygon([(x+75,158),(x+91,145),(x+91,218),(x+75,231)],fill="#9c292f")
    d.line([(312,192),(328,192)],fill="white",width=2)
    d.line([(320,184),(320,200)],fill="white",width=2)
    d.text((14,14),"TOY GARDEN - synthetic benchmark",fill="#102032")
    raw=io.BytesIO(); im.save(raw,"JPEG",quality=90)
    return raw.getvalue()


def request(client,url,token,path,method="GET",payload=None,request_id=None):
    if urlsplit(url).scheme!="https": raise ValueError("Require HTTPS")
    headers={"Modal-Authorization":"Bearer "+token} if token else {}
    if request_id: headers["X-Evaluation-Request-Id"]=request_id
    submitted_at=time.time()
    t=time.perf_counter()
    with client.stream(method,url.rstrip("/")+path,headers=headers,json=payload) as res:
        headers_ms=(time.perf_counter()-t)*1000
        chunks=[]; first_ms=None
        for chunk in res.iter_bytes():
            if chunk and first_ms is None: first_ms=(time.perf_counter()-t)*1000
            chunks.append(chunk)
        body=b"".join(chunks)
        end_ms=(time.perf_counter()-t)*1000
        timing=res.headers.get("x-evaluation-timing")
        result={"status":res.status_code,"headers_ms":headers_ms,
                "first_body_ms":first_ms,"total_ms":end_ms,"submitted_at_unix":submitted_at,
                "completed_at_unix":time.time()}
        proof=res.headers.get("x-evaluation-native-overlap")
        if proof:
            try: result["native_overlap_proof"]=json.loads(proof)
            except ValueError: pass
        if timing:
            try: result["engine_timing"]=json.loads(timing)
            except ValueError: pass
        if res.headers.get("content-type","").startswith("text/event-stream"):
            parts=[]
            for line in body.decode().splitlines():
                if not line.startswith("data:"): continue
                data=line[5:].strip()
                if not data or data=="[DONE]": continue
                event=json.loads(data)
                for choice in event.get("choices",[]): parts.append(choice.get("delta",{}).get("content") or "")
            result["reply"]="".join(parts)
            result["sse"]=True
        else:
            try: result["json"]=json.loads(body)
            except ValueError: result["json"]={}
        return result


class AllocationWatch:
    """Monitor the exact App before the first session.start. Stop on replacement/failure."""
    def __init__(self, app_id, report_path):
        if not app_id.startswith("ap-"): raise ValueError("Require exact owned App ID")
        self.app_id=app_id; self.path=Path(report_path); self.seen=set()
        self.done=threading.Event(); self.error=None
        self.thread=threading.Thread(target=self.run,daemon=True)
    def cli(self,*args,timeout=12):
        return subprocess.run([sys.executable,"-m","modal",*args,"--profile","zhangchenzer"],
                              text=True,encoding="utf-8",errors="replace",capture_output=True,timeout=timeout)
    def run(self):
        failures=0
        while not self.done.is_set():
            row={"ts":time.time()}
            try:
                r=self.cli("container","list","--app-id",self.app_id,"--json")
                if r.returncode: raise RuntimeError("container_list")
                ids={v["container_id"] for v in json.loads(r.stdout)}
                self.seen.update(ids)
                row.update(active=sorted(ids),seen=sorted(self.seen))
                logs=self.cli("app","logs",self.app_id,"--tail","25")
                if logs.returncode: raise RuntimeError("log_read")
                if any(x in logs.stdout.lower() for x in ("failed during startup","crash-looping","runner failed with exception")):
                    self.error="startup failure"
                if len(self.seen)>1:
                    self.error="replacement detected"
                forbidden=os.environ.get("LUMINE_FORBIDDEN_CONTAINER")
                if forbidden and forbidden in ids:
                    self.error="prior owner container reused"
                if os.environ.get("LUMINE_SNAPSHOT_SECOND")=="1" and ids:
                    # Check only the newly allocated container's actual logs.
                    own=self.cli("app","logs",self.app_id,"--container",next(iter(ids)),"--tail","25")
                    if own.returncode:
                        raise RuntimeError("container_log_read")
                    if ('"phase": "snapshot_pre"' in own.stdout or
                            '"event": "snapshot_pre_checkpoint"' in own.stdout):
                        self.error="second container started native initialization; not restore"
                failures=0
            except Exception as exc:
                row["diagnostic"]=type(exc).__name__
                failures+=1
                if failures>=2: self.error="monitor unavailable"
            if self.error:
                row["stop_reason"]=self.error
                try: self.cli("app","stop","-y",self.app_id)
                except Exception: pass
            with self.path.open("a",encoding="utf-8") as f:
                f.write(json.dumps(row)+"\n")
            if self.error: return
            self.done.wait(0.5)
    def start(self): self.thread.start()
    def stop(self):
        self.done.set()
        self.thread.join(timeout=25)


async def main():
    snapshot = os.environ.get("LUMINE_GPU_SNAPSHOT_EXPERIMENT") == "1"
    server=modal.Server.from_name(APP_NAME,"SnapshotSash" if snapshot else "SessionedSash",environment_name="main")
    report={"app":APP_NAME,"sdk":modal.__version__,"upstream":PIN,"turns":[],"checks":[],"ok":False}
    tokens=[]
    watchdog=AllocationWatch(os.environ['LUMINE_GPU_APP_ID'],os.environ['LUMINE_GPU_WATCH'])
    watchdog.start()
    def check(label,ok,required=True,**fields):
        report["checks"].append({"label":label,"ok":bool(ok),**fields})
        print(json.dumps(report["checks"][-1]),flush=True)
        if not ok and required: raise AssertionError(label)
    try:
        url=await asyncio.wait_for(server.get_url.aio(),timeout=30)
        template=(UPSTREAM/"server/sash/assets/default_prompt.txt").read_text(encoding="utf-8")
        system=template.replace("<thinking_mode>","Adaptive Thinking").replace("<instruction>","Walk toward the red cube in this harmless toy room. Stop in front of it.")
        with httpx.Client(timeout=20,trust_env=True,follow_redirects=False) as client:
            unauth=request(client,url,None,"/health")
            check("no_token",unauth["status"]==401,status=unauth["status"])
            start=time.perf_counter()
            a=await asyncio.wait_for(server.sessions.start.aio(idle_timeout=45),timeout=235 if snapshot else 180)
            tokens.append(a.token)
            report["session_start_to_ready_s"]=time.perf_counter()-start
            health=request(client,url,a.token,"/health")
            before=health.get("json",{})
            report["health_before"]=before
            check("native_health",health["status"]==200 and before.get("status")=="ok"
                and before.get("max_len")==131072 and before.get("tp_size")==1
                and before.get("reasoning") is True and "PRO 6000" in before.get("gpu",""))
            if snapshot:
                check("fresh_snapshot_owner", all(before.get(k)==0 for k in ("kv_seq","episode_turns","total_turns","cached_turns")))
            def turn(i, action_only=False, stream=False, c=client, request_id=None):
                raw=frame(i)
                payload={"model":"Lumine2","messages":[{"role":"system","content":system},
                          {"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/jpeg;base64,"+base64.b64encode(raw).decode()}}],"observation_index":i}],
                         "max_tokens":512,"stream":stream,"action_only":action_only}
                rec=request(c,url,a.token,"/v1/chat/completions","POST",payload,request_id=request_id or "synthetic-turn-"+str(i))
                rec.update(index=i,frame_sha256=hashlib.sha256(raw).hexdigest())
                if rec["status"]==200:
                    obj=rec.pop("json",{})
                    reply=rec.get("reply") or obj["choices"][0]["message"]["content"]
                    thought,actions=parse_output(reply)
                    rec.update(reply=reply,valid=len(actions)==6,thought_present=bool(thought),usage=obj.get("usage",{}))
                return rec
            first=turn(0,stream=True)
            report["first"]=first
            check("first_sse_action",first["status"]==200 and first.get("valid") and first.get("sse"))
            for i in range(1,13):
                rec=turn(i)
                report["turns"].append(rec)
                check("warm_action_"+str(i),rec["status"]==200 and rec.get("valid"))
            warm=[r["total_ms"] for r in report["turns"]]
            report["warm_http_p50_ms"]=statistics.median(warm)
            report["warm_http_p95_ms"]=sorted(warm)[math.ceil(len(warm)*.95)-1]
            after=request(client,url,a.token,"/health").get("json",{})
            report["health_after_turns"]=after
            check("same_session_history",after.get("episode_turns",0)>=13
                  and after.get("gpu_uuid")==before.get("gpu_uuid"))
            # The external A obtains the original native lock. Its test-only
            # predecode hook dispatches a real same-owner ASGI B before releasing.
            # This proves native admission rejection, not simultaneous decoding.
            try:
                probe=turn(13,action_only=True,request_id="synthetic-overlap-a")
                report["native_overlap"]=probe
                proof=probe.get("native_overlap_proof",{})
                check("concurrent_native_409",probe["status"]==200 and probe.get("valid")
                      and proof.get("ok") and proof.get("status")==409
                      and proof.get("held_before") and proof.get("held_after")
                      and proof.get("end_ns",0)>proof.get("start_ns",0),required=False)
            except Exception as exc:
                check("concurrent_native_409",False,required=False,error=type(exc).__name__)
            # Independent checks still execute if deterministic overlap fails.
            try:
                status=request(client,url,a.token,"/reset","POST",{})
                reset=request(client,url,a.token,"/health").get("json",{})
                report["reset_response"]=status
                report["health_after_reset"]=reset
                check("explicit_reset",status["status"]==200 and reset.get("kv_seq")==0
                      and reset.get("episode_turns")==0,required=False)
            except Exception as exc:
                check("explicit_reset",False,required=False,error=type(exc).__name__)
            await asyncio.wait_for(server.sessions.terminate.aio(a.token),timeout=20)
            tokens.remove(a.token)
            old=request(client,url,a.token,"/health")
            report["terminated_token_status"]=old["status"]
            check("terminated_token_rejected",old["status"] in (401,403,404,410),status=old["status"],required=False)
            # Do not start a second GPU session: stage 6 already proved B->409
            # under the same raw ASGI guard with a real injected session ID.
            report["cross_session_isolation"]="CPU stage6 10/10; GPU old-token status recorded separately; no B startup (avoid second allocation)"
            report["ok"]=all(row["ok"] for row in report["checks"])
    except Exception as exc:
        report["failure_type"]=type(exc).__name__
    finally:
        for token in tokens:
            try: await asyncio.wait_for(server.sessions.terminate.aio(token),timeout=15)
            except Exception as exc: report.setdefault("cleanup_errors",[]).append(type(exc).__name__)
        watchdog.stop()
        report['observed_containers']=sorted(watchdog.seen)
        report['watchdog_error']=watchdog.error
        if watchdog.error or len(watchdog.seen)!=1: report['ok']=False
        Path(os.environ["LUMINE_GPU_RESULT"]).write_text(json.dumps(report,indent=2,ensure_ascii=True),encoding="utf-8")
        print(json.dumps(report,ensure_ascii=True),flush=True)
    if not report["ok"]: raise SystemExit(1)

if __name__=="__main__": asyncio.run(main())
