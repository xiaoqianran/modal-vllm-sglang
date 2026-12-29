"""Bounded sequential capture then one new-container restore attempt."""
import asyncio
import json
import os
from pathlib import Path
import subprocess
import sys
import time

APP_ID=os.environ["LUMINE_GPU_APP_ID"]
ROOT=Path(os.environ["LUMINE_SNAPSHOT_RESULT_DIR"])
assert APP_ID.startswith("ap-")
ROOT.mkdir(exist_ok=False)
REPORT={"app_id":APP_ID,"attempts":[],"ok":False}
S=ROOT/"summary.json"
BEGIN=time.monotonic()


def save():
    S.write_text(json.dumps(REPORT,indent=2),encoding="utf-8")


def cli(*args, timeout=15):
    r=subprocess.run([sys.executable,"-m","modal",*args,"--profile","zhangchenzer"],
                     encoding="utf-8",errors="replace",capture_output=True,timeout=timeout)
    if r.returncode:
        raise RuntimeError("Modal CLI failed: "+" ".join(args[:2]))
    return r.stdout


def active(owned=True):
    args=["container","list","--json"]
    if owned:
        args+=["--app-id",APP_ID]
    return {x["container_id"] for x in json.loads(cli(*args))}


def capture_logs(cid, name):
    logs=cli("app","logs",APP_ID,"--container",cid,"--tail","500")
    (ROOT/(name+"-native.log")).write_text(logs,encoding="utf-8")
    return logs


async def task_info(cid):
    """Read-only official SDK RPC used by Modal CLI container stop preflight.

    SDK internals can change; only report the enumerated startup behavior
    and terminal result, never arbitrary task result payloads.
    """
    from modal.client import _Client
    from modal_proto import api_pb2
    client=await _Client.from_env()
    response=await asyncio.wait_for(client._stub.TaskGetInfo(api_pb2.TaskGetInfoRequest(task_id=cid)),timeout=10)
    if response.app_id!=APP_ID:
        raise RuntimeError("Unexpected task App")
    info=response.info
    behavior=api_pb2.TaskInfo.DESCRIPTOR.fields_by_name["snapshot_behavior"].enum_type.values_by_number[info.snapshot_behavior].name
    status=api_pb2.GenericResult.DESCRIPTOR.fields_by_name["status"].enum_type.values_by_number[info.result.status].name
    return {"container_id":info.id,"app_id":response.app_id,"snapshot_behavior":behavior,
            "result_status":status,"finished_at":info.finished_at}


def wait_empty(allowed, timeout=40):
    deadline=time.monotonic()+timeout
    while time.monotonic()<deadline:
        ids=active()
        if ids-allowed:
            raise RuntimeError("Unexpected container allocated")
        if not ids:
            return True
        time.sleep(1)
    return False


def run_one(name, previous=None):
    remaining=550-(time.monotonic()-BEGIN)
    if remaining<60:
        raise RuntimeError("Total GPU experiment deadline reached")
    env={**os.environ,"LUMINE_GPU_RESULT":str(ROOT/(name+".json")),
         "LUMINE_GPU_WATCH":str(ROOT/(name+"-watch.jsonl")),
         "LUMINE_GPU_SNAPSHOT_EXPERIMENT":"1"}
    if previous:
        env.update(LUMINE_FORBIDDEN_CONTAINER=previous,LUMINE_SNAPSHOT_SECOND="1")
    started=time.time()
    p=subprocess.run([sys.executable,"tools/lumine_session_gpu_client.py"],env=env,
                     timeout=min(265,remaining),check=False)
    path=ROOT/(name+".json")
    result=json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    observed=result.get("observed_containers",[])
    row={"name":name,"start_unix":started,"end_unix":time.time(),"returncode":p.returncode,
         "client_ok":result.get("ok",False),"observed":observed,"watchdog_error":result.get("watchdog_error")}
    REPORT["attempts"].append(row)
    save()
    if len(observed)!=1 or observed[0]==previous:
        raise RuntimeError("Expected one fresh tracked container")
    cid=observed[0]
    logs=capture_logs(cid,name)
    # The Modal system record, not our own hook message, confirms capture.
    row["platform_capture"]="snapshot created." in logs.lower()
    row["platform_restore"]="restoring function from memory snapshot" in logs.lower()
    row["native_pre_checkpoint"]='"event": "snapshot_pre_checkpoint"' in logs
    row["native_post_ready"]='"event": "snapshot_post_ready"' in logs
    save()
    print(json.dumps(row),flush=True)
    return row,cid


try:
    if active() or active(False):
        raise RuntimeError("Expected idle account before GPU experiment")
    first,cid=run_one("capture")
    if not (first["client_ok"] and first["native_pre_checkpoint"] and first["native_post_ready"]):
        raise RuntimeError("Capture candidate failed; no restore attempt")
    if not wait_empty({cid}):
        raise RuntimeError("First owner container did not release; no restore attempt")
    REPORT["first_container_released"]=True
    # Wait for platform metadata while the same deployment remains alive.
    # A client success alone does not confirm that a reusable snapshot exists.
    for _ in range(3):
        logs=capture_logs(cid,"capture-final")
        first["platform_capture"]=first["platform_capture"] or "snapshot created." in logs.lower()
        try:
            first["task_info"]=asyncio.run(task_info(cid))
        except Exception as exc:
            first["task_info_error"]=type(exc).__name__
        meta=first.get("task_info",{})
        platform_startup=meta.get("snapshot_behavior")=="TASK_SNAPSHOT_BEHAVIOR_SNAPSHOT" and meta.get("result_status")=="GENERIC_STATUS_SUCCESS" and bool(meta.get("finished_at"))
        if first["platform_capture"] or platform_startup:
            break
        time.sleep(2)
    save()
    if not (first["platform_capture"] or platform_startup):
        raise RuntimeError("Capture not proven; no restore attempt")
    second,cid2=run_one("restore",previous=cid)
    restore_startup=False
    if second["client_ok"] and wait_empty({cid2}):
        try:
            second["task_info"]=asyncio.run(task_info(cid2))
            meta=second["task_info"]
            restore_startup=(meta.get("snapshot_behavior")=="TASK_SNAPSHOT_BEHAVIOR_RESTORE"
                             and meta.get("result_status")=="GENERIC_STATUS_SUCCESS"
                             and bool(meta.get("finished_at")))
        except Exception as exc:
            second["task_info_error"]=type(exc).__name__
        logs=capture_logs(cid2,"restore-final")
        second["platform_restore"]=second["platform_restore"] or "restoring function from memory snapshot" in logs.lower()
    REPORT["restore_proven"]=bool(second["client_ok"] and (second["platform_restore"] or restore_startup)
                                  and not second["platform_capture"] and not second["native_pre_checkpoint"]
                                  and second["native_post_ready"] and cid2!=cid)
    REPORT["ok"]=REPORT["restore_proven"]
except Exception as exc:
    REPORT["failure"]=str(exc) if isinstance(exc,RuntimeError) else type(exc).__name__
finally:
    try:
        cli("app","stop","-y",APP_ID,timeout=20)
    except Exception as exc:
        REPORT["stop_error"]=type(exc).__name__
    try:
        deadline=time.monotonic()+40
        while time.monotonic()<deadline:
            REPORT["owned_after"]=sorted(active())
            rows=json.loads(cli("app","list","--json"))
            REPORT["terminal_app"]=next((row for row in rows if row.get("app_id")==APP_ID),None)
            if not REPORT["owned_after"] and (REPORT["terminal_app"] or {}).get("state")=="stopped":
                break
            time.sleep(1)
        REPORT["account_after"]=sorted(active(False))
    except Exception as exc:
        REPORT["cleanup_error"]=type(exc).__name__
    REPORT["elapsed_s"]=time.monotonic()-BEGIN
    if REPORT.get("owned_after")!=[] or (REPORT.get("terminal_app") or {}).get("state")!="stopped":
        REPORT["ok"]=False
    save()
    print(json.dumps(REPORT),flush=True)
if not REPORT["ok"]:
    raise SystemExit(1)
