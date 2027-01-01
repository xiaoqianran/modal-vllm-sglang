"""Bounded TRELLIS.2 native WanGP Shape + Texture benchmark."""
import argparse
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "3d-001-wangp-pixal3d"
sys.path[:0] = [str(HERE.parents[1]), str(BASE)]
from wangp_preflight import build_image
from wangp_runner import SOURCE, check_image
from runtime.utils.files import atomic_json, read_json, download_volume_file
from runtime.config.storage import volume_key

from trellis2_runner import SETTINGS, preflight, run_gpu

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--phase",choices=["cpu","gpu"],required=True)
    p.add_argument("--profile",required=True)
    p.add_argument("--workspace",required=True)
    p.add_argument("--environment",default="main")
    p.add_argument("--image",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--run-id",required=True)
    p.add_argument("--preflight",type=Path)
    p.add_argument("--execute",action="store_true")
    a=p.parse_args()
    from runtime.utils.outputs import validate_path_component
    validate_path_component(a.run_id)
    data=a.image.read_bytes(); info=check_image(data)
    spec=read_json(HERE/"model.candidate.json")
    shared=read_json(BASE/"model.vecshape.candidate.json")
    lock=read_json(HERE/"weight-lock.json")
    if not a.execute:
        print(json.dumps({"status":"plan","input":info,"settings":SETTINGS,"phase":a.phase})); return
    if a.output.exists(): raise FileExistsError(a.output)
    if any(os.getenv(k) for k in ("MODAL_TOKEN_ID","MODAL_TOKEN_SECRET","MODAL_SERVER_URL")):
        raise RuntimeError("Remove token overrides")
    os.environ.update(MODAL_PROFILE=a.profile,MODAL_ENVIRONMENT=a.environment)
    import modal
    from runtime.serving.modal_setup import model_mounts, model_volume
    if modal.Workspace.from_context().hydrate().name!=a.workspace: raise RuntimeError("Wrong workspace")
    gpu=a.phase=="gpu"
    gate=read_json(a.preflight) if gpu and a.preflight else None
    if gpu and (not gate or gate["status"]!="passed" or gate["input"]!=info or gate["settings"]!=SETTINGS or gate["source"]!=SOURCE or gate.get("workspace")!=a.workspace or gate.get("environment")!=a.environment):
        raise RuntimeError("Matching CPU gate required")
    image=build_image(BASE/"model.vecshape.candidate.json","sprint3d","vecshape").add_local_file(HERE/"trellis2_runner.py",remote_path="/opt/trellis2_runner.py",copy=False)
    app=modal.App("trellis2-native-"+a.phase+"-"+a.run_id)
    fn=app.function(image=image,gpu="RTX-PRO-6000" if gpu else None,cpu=8 if gpu else 2,
        memory=(32768,65536) if gpu else 8192,timeout=900 if gpu else 300,startup_timeout=240 if gpu else 300,
        min_containers=0,max_containers=1,buffer_containers=0,retries=0,scaledown_window=2,
        single_use_containers=True,volumes=model_mounts(spec),serialized=False)(run_gpu if gpu else preflight)
    from bounded_app import bounded_run
    with modal.enable_output(),bounded_run(app,a.output,environment_name=a.environment):
        print("APP_ID",app.app_id,flush=True)
        call=fn.spawn(a.run_id,data,spec,shared,lock,gate) if gpu else fn.spawn(data,spec,shared,lock)
        print("CALL_ID",call.object_id,flush=True)
        try: result=call.get(timeout=1140 if gpu else 600)
        except BaseException:
            call.cancel(terminate_containers=True); raise
        result.update(app_id=app.app_id,call_id=call.object_id,workspace=a.workspace,environment=a.environment)
    if gpu:
        for name,sha in result["artifacts"].items():
            download_volume_file(model_volume(),volume_key(f"/model-results/trellis2-native/{a.run_id}/{name}"),
                a.output.parent/(a.run_id+"-"+name),expected_sha256=sha,refuse_existing=True,max_bytes=512*1024*1024)
    atomic_json(a.output,result);print(json.dumps(result))
if __name__=="__main__":main()
