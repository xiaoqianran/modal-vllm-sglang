"""WanGP CPU gate and one explicitly bounded native GPU execution."""
import argparse
import json
import os
from pathlib import Path
import shlex
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]))
from wangp_runner import SOURCE,check_image
from runtime.config.model_spec import validate
from runtime.utils.files import atomic_json,read_json
from runtime.utils.outputs import validate_path_component

WHEELS=(
 "https://github.com/deepbeepmeep/kernels/releases/download/Flash2/flash_attn-2.8.3%2Bcu130torch2.10-cp311-cp311-linux_x86_64.whl#sha256=a90060d3a96a3f85852940af13522433867529ed66f047c25d1391aace3bb998",
 "https://github.com/deepbeepmeep/WGPKernels/releases/download/v1.9.0/wgpkernels-1.9.0%2Bcu130-py3-none-linux_x86_64.whl#sha256=c6e19fddb1db1f4e884acf07fd7a21cec55489655e2aa80f8d250f98e9b5e41f",
 "https://github.com/deepbeepmeep/SageGP/releases/download/v1.0.6/sagegp-1.0.6%2Bcu130torch2.10.0andhigher-cp310-abi3-linux_x86_64.whl#sha256=9ed4573a56e2a6d512b8c50db5e46022b9c14494e8c6e54c48291ce98618772c",
)
def image_commands(uv_backend="xatlas",shape_backend="pixal3d"):
    commands = [
      "git init /opt/wangp-src && cd /opt/wangp-src && git remote add origin https://github.com/deepbeepmeep/WanGP.git && "
      f"git fetch --depth 1 origin {SOURCE} && git checkout --detach FETCH_HEAD && test $(git rev-parse HEAD) = {SOURCE}",
      "uv pip install --system --only-binary=:all: --index-url https://download.pytorch.org/whl/cu130 torch==2.10.0 torchvision==0.25.0 torchaudio==2.10.0",
      "printf '%s\\n' 'torch==2.10.0' 'torchvision==0.25.0' 'torchaudio==2.10.0' 'triton==3.6.0' >/tmp/wangp-constraints.txt && "
      "uv pip install --system --constraint /tmp/wangp-constraints.txt -r /opt/wangp-src/requirements.txt",
      "uv pip install --system --no-deps --require-hashes " + " ".join(shlex.quote(wheel) for wheel in WHEELS),
      "uv pip check --system",
    ]
    if uv_backend=="sprint3d":
        from uv_atlas import install_command
        commands.append(install_command())
    if shape_backend=="vecshape":
        from vecshape_runner import install_commands
        commands.extend(install_commands())
    return commands

def validate_receipts(receipt,audit,reference,workspace,environment,uv_backend,shape_backend,supra_static_kv,residency,direct_level=1024):
    """Shared fail-closed CPU/weight gate for single and serial batch execution."""
    suffix=".vecshape" if shape_backend=="vecshape" else ""
    for k,v in {"status":"passed","source":SOURCE,"input":reference,"workspace":workspace,"environment":environment}.items():
        if receipt.get(k)!=v: raise RuntimeError("Preflight mismatch: "+k)
    if receipt.get("direct3d_level",1024) != direct_level:
        raise RuntimeError("Preflight Direct3D geometry level mismatch")
    if receipt.get("residency","staged") != residency:
        raise RuntimeError("Preflight residency policy mismatch")
    if residency=="resident" and not (receipt.get("weight_plan") or {}).get("selected_payload_bytes"):
        raise RuntimeError("Missing resident weight header plan")
    if receipt.get("uv_backend","xatlas")!=uv_backend:
        raise RuntimeError("CPU preflight UV backend mismatch")
    if uv_backend=="sprint3d":
        from uv_atlas import ATLAS_SOURCE,ATLAS_FILES
        gate=receipt.get("uv_gate",{})
        if gate.get("source")!=ATLAS_SOURCE or gate.get("sha256")!=ATLAS_FILES["sprint_uv.py"] or not gate.get("fixture",{}).get("topology_exact"):
            raise RuntimeError("Sprint3D CPU gate mismatch")
    if receipt.get("shape_backend","pixal3d")!=shape_backend:
        raise RuntimeError("CPU preflight shape backend mismatch")
    if shape_backend=="vecshape":
        from vecshape_runner import VECSHAPE_SOURCE,VECSHAPE_DEFAULTS,VECSHAPE_GRID
        gate=receipt.get("shape_gate") or {}
        if residency=="resident" and (gate.get("binary_handoff",{}).get("triangle_corners_exact") is not True
                                     or set(gate.get("logical_weight_bytes",{})) != {"dit","decoder","image_encoder"}):
            raise RuntimeError("VecShape residency/PLY CPU validation missing")
        if (gate.get("status")!="passed" or gate.get("source")!=VECSHAPE_SOURCE
                or gate.get("sampling")!=VECSHAPE_DEFAULTS or gate.get("grid")!=VECSHAPE_GRID
                or gate.get("gpu_tested") is not False):
            raise RuntimeError("VecShape CPU gate mismatch")
    from supra_speedups import validate_preflight
    validate_preflight(receipt,supra_static_kv)
    fingerprint=receipt["fingerprint"]

    lock=read_json(HERE/f"weight-lock{suffix}.json")
    expected={k+"/"+n:e for k,files in lock.items() for n,e in files.items()}
    actual=audit.get("files",{})
    if (audit.get("status")!="passed" or audit.get("fingerprint")!=fingerprint
            or set(actual)!=set(expected)
            or any(actual[n]["bytes"]!=e["size"] or (e["sha256"] and actual[n]["sha256"]!=e["sha256"]) for n,e in expected.items())):
        raise RuntimeError("Weights audit does not match the CPU gate")
    return fingerprint

def build_image(specpath,uv_backend,shape_backend):
    from runtime.serving.modal_setup import runtime_image
    return runtime_image("debian_slim",python_version="3.11",uv_packages=["uv"],
        apt_packages=["git","ffmpeg","libgl1","libglib2.0-0","libportaudio2","libsndfile1","build-essential","pkg-config"],
        commands=image_commands(uv_backend,shape_backend),env={"HF_HUB_OFFLINE":"1","TRANSFORMERS_OFFLINE":"1","PYTHONUNBUFFERED":"1"},
        files=[(specpath,"/opt/wangp-spec.json"),(HERE/"wangp_runner.py","/opt/wangp_runner.py"),(HERE/"uv_atlas.py","/opt/uv_atlas.py"),(HERE/"vecshape_runner.py","/opt/vecshape_runner.py"),
               (HERE/"supra_speedups.py","/opt/supra_speedups.py"),(HERE/"resident_3d.py","/opt/resident_3d.py")])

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
        memory=gpu_memory if gpu else 8192, timeout=1500 if gpu else 300, startup_timeout=300,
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
            receipt=call.get(timeout=1800 if gpu else 600)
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
