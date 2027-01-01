"""A bounded serial batch of native VecShape→Direct3D→SUPRA 4K research calls."""
import argparse
import json
import os
from pathlib import Path
import sys
import time

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]))
from wangp_preflight import build_image,validate_receipts
from runtime.config.model_spec import validate
from runtime.utils.files import atomic_json,read_json
from runtime.utils.outputs import validate_path_component
from wangp_runner import check_image,generate,preflight_batch

SHAPE="vecshape"
UV="sprint3d"
RESIDENCY="staged"
GPU_MEMORY=65536
GPU_COUNT=1
MAX_ITEMS=5

def read_manifest(path,run_id):
    validate_path_component(run_id)
    values=read_json(path)
    if not isinstance(values,list) or not 1<=len(values)<=MAX_ITEMS:
        raise ValueError("Expected 1–5 explicitly authorized input images")
    result={}
    for entry in values:
        item=entry["id"]
        validate_path_component(item)
        name=run_id+"-"+item
        validate_path_component(name)
        if name in result: raise ValueError("Duplicate batch item")
        source=Path(entry["path"])
        if not source.is_absolute(): source=path.parent/source
        data=source.read_bytes()
        reference=check_image(data)
        if reference["sha256"]!=entry["sha256"]: raise ValueError("Input SHA mismatch: "+item)
        result[name]=(data,reference)
    return result

def batch_gate(receipt,audit,inputs,workspace,environment,kv):
    refs={name:ref for name,(_,ref) in inputs.items()}
    if receipt.get("inputs")!=refs:
        raise RuntimeError("Batch CPU input identities mismatch")
    # Verify every input ran the official preprocessing in the isolated process.
    expected=[refs[name] for name in refs]
    if receipt.get("shape_gate",{}).get("input_checks")!=expected:
        raise RuntimeError("Batch VecShape preprocessing gate mismatch")
    return validate_receipts(receipt,audit,expected[0],workspace,environment,UV,SHAPE,kv,RESIDENCY)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--phase",choices=("preflight","gpu"),default="preflight")
    p.add_argument("--manifest",required=True,type=Path)
    p.add_argument("--run-id",required=True)
    p.add_argument("--profile",required=True)
    p.add_argument("--workspace",required=True)
    p.add_argument("--environment",default="main")
    p.add_argument("--output",required=True,type=Path)
    p.add_argument("--preflight",type=Path)
    p.add_argument("--weights-audit",type=Path)
    p.add_argument("--supra-static-kv",action="store_true")
    p.add_argument("--academic-research",action="store_true")
    p.add_argument("--execute",action="store_true")
    args=p.parse_args()
    inputs=read_manifest(args.manifest,args.run_id)
    refs={name:ref for name,(_,ref) in inputs.items()}
    if not args.execute:
        print(json.dumps({"status":"plan","phase":args.phase,"inputs":refs,"gpu_limit":GPU_COUNT,
                          "shape_backend":SHAPE,"uv_backend":UV,"residency":RESIDENCY,"supra_static_kv_enabled":args.supra_static_kv}))
        return
    if not args.academic_research: p.error("SUPRA-Tex material uses Qwen Research License; research only")
    if args.output.exists(): raise FileExistsError(args.output)
    if any(os.getenv(k) for k in ("MODAL_TOKEN_ID","MODAL_TOKEN_SECRET","MODAL_SERVER_URL")):
        p.error("Remove token/server overrides to select explicit profile")
    os.environ.update(MODAL_PROFILE=args.profile,MODAL_ENVIRONMENT=args.environment)
    gpu=args.phase=="gpu"
    fingerprint=None
    if gpu:
        if not args.preflight or not args.weights_audit: p.error("Batch GPU requires CPU and weight-audit receipts")
        fingerprint=batch_gate(read_json(args.preflight),read_json(args.weights_audit),inputs,args.workspace,args.environment,args.supra_static_kv)
    import modal
    from runtime.serving.modal_setup import model_mounts,model_volume
    from runtime.config.storage import volume_key
    from runtime.utils.files import download_volume_file
    if modal.Workspace.from_context().hydrate().name!=args.workspace: raise RuntimeError("Modal workspace mismatch")
    specpath=HERE/"model.vecshape.candidate.json"
    spec=validate(read_json(specpath))
    image=build_image(specpath,UV,SHAPE)
    app=modal.App("wangp-3d-batch-"+args.phase+"-"+args.run_id)
    fn=app.function(image=image,gpu="RTX-PRO-6000" if gpu else None,cpu=8 if gpu else 2,
        memory=GPU_MEMORY if gpu else 8192,timeout=1500 if gpu else 300,startup_timeout=300,
        min_containers=0,max_containers=GPU_COUNT,buffer_containers=0,retries=0,scaledown_window=2,
        single_use_containers=True,volumes=model_mounts(spec),serialized=False)(generate if gpu else preflight_batch)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    if not gpu:
        with modal.enable_output(),app.run(environment_name=args.environment):
            print("APP_ID",app.app_id,flush=True)
            call=fn.spawn([(name,data) for name,(data,_) in inputs.items()],UV,SHAPE,args.supra_static_kv)
            print("CALL_ID",call.object_id,flush=True)
            try:
                receipt=call.get(timeout=600)
            except BaseException:
                call.cancel(terminate_containers=True)
                raise
            receipt.update(app_id=app.app_id,call_id=call.object_id,workspace=args.workspace,environment=args.environment)
        atomic_json(args.output,receipt)
        print(json.dumps(receipt),flush=True)
        return

    receipt={"status":"running","inputs":refs,"items":{},"workspace":args.workspace,"environment":args.environment,
             "gpu_count":GPU_COUNT,"single_use_containers":True,"fingerprint":fingerprint,"residency":RESIDENCY,
             "supra_static_kv_enabled":args.supra_static_kv}
    start=time.perf_counter()
    with modal.enable_output(),app.run(environment_name=args.environment):
        receipt["app_id"]=app.app_id
        print("APP_ID",app.app_id,flush=True)
        atomic_json(args.output,receipt)
        # A fresh container per image prevents native global allocator/session/hook leakage.
        # Never spawn a later GPU before the previous exact call completes.
        for name,(data,ref) in inputs.items():
            item={"status":"running","input":ref}
            receipt["items"][name]=item
            call=fn.spawn(name,data,fingerprint,UV,GPU_MEMORY,SHAPE,args.supra_static_kv,RESIDENCY)
            item["call_id"]=call.object_id
            atomic_json(args.output,receipt)
            print("ITEM_CALL",name,call.object_id,flush=True)
            try:
                result=call.get(timeout=1800)
                if result["status"]!="passed" or result["input"]!=ref or result.get("residency","staged")!=RESIDENCY:
                    raise RuntimeError("GPU receipt does not match frozen item")
            except BaseException as exc:
                call.cancel(terminate_containers=True)
                item.update(status="failed",error=str(exc))
                atomic_json(args.output,receipt)
                print("ITEM_FAILED",name,str(exc),flush=True)
                # Abort remaining lane rather than silently repeat a systemic failure.
                break
            result.update(app_id=app.app_id,call_id=call.object_id,workspace=args.workspace,environment=args.environment)
            receipt["items"][name]=result
            atomic_json(args.output,receipt)
            atomic_json(args.output.parent/(name+".json"),result)
            print("ITEM_DONE",name,json.dumps(result),flush=True)
    receipt["gpu_batch_client_seconds"]=time.perf_counter()-start
    # All GPU calls ended; retrieving artifacts cannot keep a GPU worker warm.
    for name,result in receipt["items"].items():
        if result["status"]!="passed": continue
        for artifact,sha in result["artifacts"].items():
            download_volume_file(model_volume(),volume_key(f"/model-results/wangp-3d/{name}/{artifact}"),
                args.output.parent/(name+"-"+artifact),expected_sha256=sha,refuse_existing=True,max_bytes=512*1024*1024)
    receipt["status"]="passed" if len(receipt["items"])==len(inputs) and all(x["status"]=="passed" for x in receipt["items"].values()) else "partial_or_failed"
    receipt["skipped"]=list(set(inputs)-set(receipt["items"]))
    receipt["total_client_seconds"]=time.perf_counter()-start
    atomic_json(args.output,receipt)
    print("BATCH_DONE",json.dumps(receipt),flush=True)
    if receipt["status"]!="passed": sys.exit(1)

if __name__=="__main__": main()
