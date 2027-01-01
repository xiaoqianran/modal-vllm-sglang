"""WanGP CPU gate and one explicitly bounded native GPU execution."""
import argparse
import json
import os
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]))
from wangp_runner import SOURCE,check_image
from runtime.config.model_spec import validate
from runtime.utils.files import atomic_json,read_json
from runtime.utils.outputs import validate_path_component

# Retain the historical public names, but all sibling scripts import wangp_preflight.
from wangp_preflight import WHEELS, image_commands, validate_receipts, build_image

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--phase",choices=["preflight","gpu"],default="preflight")
    p.add_argument("--profile",required=True)
    p.add_argument("--workspace",required=True)
    p.add_argument("--environment",default="main")
    p.add_argument("--image",required=True,type=Path)
    p.add_argument("--run-id",required=True)
    p.add_argument("--output",required=True,type=Path)
    p.add_argument("--preflight",type=Path)
    p.add_argument("--weights-audit",type=Path)
    p.add_argument("--uv-backend",choices=("xatlas","sprint3d"),default="sprint3d")
    p.add_argument("--direct3d-level",type=int,choices=(1024,1536),default=1024,help="BF16 cascade endpoint; 1536 adds the third geometry pass, not texture resolution.")
    p.add_argument("--shape-backend",choices=("pixal3d","vecshape"),default="vecshape")
    p.add_argument("--residency",choices=("resident","staged"),default=None,
                   help="Default: strict GPU residency for VecShape. Use staged for the verified low-VRAM baseline.")
    p.add_argument("--supra-static-kv",action="store_true",
                   help="Opt-in exact static observation K/V reuse; no model/steps/quality changes")
    p.add_argument("--academic-research",action="store_true")
    p.add_argument("--execute",action="store_true")
    args=p.parse_args()
    from resident_3d import resolve_policy
    policy=resolve_policy(args.shape_backend,args.residency)
    validate_path_component(args.run_id)
    data=args.image.read_bytes()
    reference=check_image(data)
    if not args.execute:
        print(json.dumps({"status":"plan","source":SOURCE,"input":reference,"phase":args.phase,"uv_backend":args.uv_backend,"shape_backend":args.shape_backend,
                          "residency":policy,"direct3d_level":args.direct3d_level,"supra_static_kv_enabled":args.supra_static_kv}))
        return
    if not args.academic_research:
        p.error("SUPRA-Tex material adapter uses Qwen Research License; research only")
    if args.output.exists():
        raise FileExistsError(args.output)
    if any(os.getenv(k) for k in ("MODAL_TOKEN_ID","MODAL_TOKEN_SECRET","MODAL_SERVER_URL")):
        p.error("Remove token/server overrides to select explicit profile")
    os.environ.update(MODAL_PROFILE=args.profile,MODAL_ENVIRONMENT=args.environment)
    gpu=args.phase=="gpu"
    fingerprint=None
    suffix=".vecshape" if args.shape_backend=="vecshape" else ""
    if gpu:
        if not args.preflight or not args.weights_audit: p.error("GPU requires CPU and weights-audit receipts")
        receipt=read_json(args.preflight)
        fingerprint=validate_receipts(receipt,read_json(args.weights_audit),reference,args.workspace,args.environment,
                                      args.uv_backend,args.shape_backend,args.supra_static_kv,policy,args.direct3d_level)
    import modal
    from runtime.serving.modal_setup import model_mounts,model_volume
    from runtime.config.storage import volume_key
    from runtime.utils.files import download_volume_file
    from wangp_runner import preflight,generate
    if modal.Workspace.from_context().hydrate().name !=args.workspace:
        raise RuntimeError("Modal workspace mismatch")
    specpath=HERE/f"model{suffix}.candidate.json"
    spec=validate(read_json(specpath))
    image=build_image(specpath,args.uv_backend,args.shape_backend)
    app=modal.App("wangp-3d-"+args.phase+"-"+args.run_id)
    gpu_memory=65536 if args.uv_backend=="sprint3d" else 131072
    fn=app.function(image=image,gpu="RTX-PRO-6000" if gpu else None,cpu=8 if gpu else 2,
        memory=gpu_memory if gpu else 8192, timeout=900 if gpu else 300, startup_timeout=240 if gpu else 300,
        min_containers=0,max_containers=1,buffer_containers=0,retries=0,scaledown_window=2,
        single_use_containers=True,volumes=model_mounts(spec),serialized=False)(generate if gpu else preflight)
    from bounded_app import bounded_run
    with modal.enable_output(),bounded_run(app,args.output,environment_name=args.environment):
        print("APP_ID",app.app_id,flush=True)
        if gpu:
            expected_shape=receipt["shape_gate"]["logical_weight_bytes"] if policy=="resident" else None
            call=fn.spawn(args.run_id,data,fingerprint,args.uv_backend,gpu_memory,args.shape_backend,args.supra_static_kv,policy,expected_shape,args.direct3d_level)
        else:
            call=fn.spawn(data,args.uv_backend,args.shape_backend,args.supra_static_kv,policy,direct_level=args.direct3d_level)
        print("CALL_ID",call.object_id,flush=True)
        try:
            receipt=call.get(timeout=1140 if gpu else 600)
        except BaseException:
            call.cancel(terminate_containers=True)
            raise
        receipt.update(app_id=app.app_id,call_id=call.object_id,workspace=args.workspace,environment=args.environment)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    if gpu:
        for name,sha in receipt["artifacts"].items():
            download_volume_file(model_volume(),volume_key(f"/model-results/wangp-3d/{args.run_id}/{name}"),
                args.output.parent/(args.run_id+"-"+name),expected_sha256=sha,refuse_existing=True,
                max_bytes=512*1024*1024)
    atomic_json(args.output,receipt)
    print(json.dumps(receipt))

if __name__=="__main__":
    main()
