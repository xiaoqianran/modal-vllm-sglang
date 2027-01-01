"""Research-only native BLIP-3D. Offline plan by default; explicitly opt into each paid phase."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE),str(HERE.parents[1])]
from blip_contract import SOURCE,TRELLIS,GPU,TIMEOUT,STARTUP,contract,selection,spec_for,wire_signature
from runtime.utils.files import atomic_json,download_volume_file
from runtime.config.storage import volume_key
from runtime.serving.mesh_gpu import PRO,ADA,GPUS,TRELLIS_WHEELS,gpu_profile,tool_install_commands,require_profile,host_memory,host_memory_record


def image(gpu=PRO):
    from runtime.serving.modal_setup import runtime_image
    wheels=(HERE/"native-wheels.txt").read_text(encoding="utf-8-sig").splitlines()
    if len(wheels)!=5 or not all(re.fullmatch(r"https://github\.com/[^\s]+#sha256=[0-9a-f]{64}",x) for x in wheels):
        raise ValueError("Unpinned native wheel(s)")
    return runtime_image("debian_slim",python_version="3.11",uv_packages=["uv"],
        apt_packages=["git","libgl1","libglib2.0-0"],commands=[
         "uv pip install --system --only-binary=:all: --index-url https://download.pytorch.org/whl/cu130 torch==2.10.0 torchvision==0.25.0",
         "printf '%s\\n' 'torch==2.10.0' 'torchvision==0.25.0' 'triton==3.6.0' >/tmp/blip-constraints && "
         "uv pip install --system --only-binary=:all: -c /tmp/blip-constraints "
         "transformers==5.2.0 accelerate==1.7.0 safetensors==0.7.0 timm==1.0.24 numpy==1.26.4 pillow==13.0.0 "
         "pyyaml==6.0.3 orjson==3.11.7 trimesh==4.11.2 scipy==1.15.3 huggingface-hub==1.20.1 "
         "opencv-python-headless==4.10.0.84 easydict==1.15 plyfile==1.1.3 zstandard==0.25.0 "
         "einops kornia imageio imageio-ffmpeg tqdm psutil packaging nvidia-ml-py",
         "uv pip install --system --no-deps --require-hashes "+" ".join(shlex.quote(w) for w in wheels),
         "git init /opt/blip-src && cd /opt/blip-src && git remote add origin https://github.com/SalesforceAIResearch/BLIP-3D.git && "
         f"git fetch --depth 1 origin {SOURCE} && git checkout --detach FETCH_HEAD && test $(git rev-parse HEAD) = {SOURCE} && "
         "git submodule update --init --depth 1 third_party/TRELLIS.2 && cd third_party/TRELLIS.2 && "
         f"test $(git rev-parse HEAD) = {TRELLIS} && git apply ../patches/trellis2-blip3d.patch",
         "python -c \"import importlib.util,pathlib,shutil;p=pathlib.Path(importlib.util.find_spec(\x27o_voxel\x27).origin).parent;shutil.copyfile(\x27/opt/blip-src/third_party/TRELLIS.2/o-voxel/o_voxel/postprocess.py\x27,p/\x27postprocess.py\x27)\"",
         "uv pip check --system && python -c 'import trimesh, scipy, cv2, transformers; from PIL import features; assert features.check(\"webp\")'"]+tool_install_commands(gpu),
         env={"PYTHONPATH":"/opt/blip-src:/opt","HF_HUB_OFFLINE":"1","TRANSFORMERS_OFFLINE":"1","PYTHONNOUSERSITE":"1",
              "USE_HUB_KERNELS":"NO","BLIP3D_PORTABLE":"0","TORCHDYNAMO_DISABLE":"1",
              "TRITON_CACHE_DIR":"/data/compile-cache/blip3d/"+SOURCE[:12]+"-torch210-cu130-"+gpu_profile(gpu)["sm"],
              "PYTHONUNBUFFERED":"1",**({"TORCH_CUDA_ARCH_LIST":"8.9"} if gpu==ADA else {})},files=[(HERE/n,"/opt/"+n) for n in ("blip_contract.py","blip_worker.py","weights.lock.json")])


def confirm_release(app_id, env, failed, cli=subprocess.run, wait=time.sleep):
    if not re.fullmatch(r"ap-[A-Za-z0-9]{22}",app_id): raise ValueError("Unsafe app id")
    def run(args,check=True):
        return cli([sys.executable,"-m","modal",*args,"--env",env],text=True,capture_output=True,timeout=25,check=check)
    if failed: run(["app","stop",app_id,"--yes"],check=False)
    for i in range(6):
        apps=json.loads(run(["app","list","--json"]).stdout)
        cs=json.loads(run(["container","list","--app-id",app_id,"--json"]).stdout)
        row=next((r for r in apps if r.get("app_id",r.get("App ID"))==app_id),{})
        if row.get("state",row.get("State","")).lower()=="stopped" and cs==[]: return True
        if i==1 and not failed: run(["app","stop",app_id,"--yes"],check=False)
        if i<5: wait(2)
    raise RuntimeError(f"Release unverified: {app_id}; manually read app and owned container lists")


def finish_download_apps(names, env, failed):
    # UUID-derived App names belong only to this invocation; never stop by name.
    proc=subprocess.run([sys.executable,"-m","modal","app","list","--env",env,"--json"],capture_output=True,
                        text=True,check=True,timeout=25)
    rows=json.loads(proc.stdout)
    ids={r.get("app_id",r.get("App ID")) for r in rows if r.get("description",r.get("Description",r.get("Name"))) in names}
    for app_id in ids: confirm_release(app_id,env,failed)
    if not ids: raise RuntimeError("Could not independently verify ephemeral CPU Apps for this download")
    return sorted(ids)


def matching(gate,context):
    return bool(isinstance(gate,dict) and gate.get("phase")=="cpu" and gate.get("status")=="passed" and
                gate.get("release_verified") is True and gate.get("sha_checked") is True and
                gate.get("cache_fingerprint") and all(gate.get(k)==v for k,v in context.items()))


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--phase",choices=("plan","download","cpu","gpu"),default="plan")
    p.add_argument("--gpu",choices=GPUS,default=PRO,help="L40S is an explicit unvalidated Ada candidate")
    p.add_argument("--ram-gib",type=int,choices=(16,32),help="Soft host RAM request; retain 96 GiB hard cap")
    p.add_argument("--resolution",type=int,choices=(512,1024),default=1024)
    p.add_argument("--material",choices=("geometry","pbr"),default="pbr")
    p.add_argument("--material-diagnostic",action="store_true",help="Opt-in raw voxel and sample-hit capture")
    g=p.add_mutually_exclusive_group(required=True);g.add_argument("--text");g.add_argument("--image",type=Path,nargs="+")
    p.add_argument("--seed",type=int,default=42);p.add_argument("--repeat",type=int,choices=(1,2),default=1)
    p.add_argument("--profile");p.add_argument("--workspace");p.add_argument("--environment",default="main")
    p.add_argument("--execute",action="store_true");p.add_argument("--private-research",action="store_true")
    p.add_argument("--confirm-dino-rights",action="store_true",help="I have authorization for the official Meta DINOv3 weights")
    p.add_argument("--run-id");p.add_argument("--output",type=Path);p.add_argument("--cpu-receipt",type=Path)
    a=p.parse_args(argv)
    if a.material_diagnostic and a.material!="pbr":p.error("Material diagnostic requires PBR")
    paths=a.image or []
    if len(paths)>4 or any(f.stat().st_size>8*1024**2 for f in paths): p.error("At most 4 images, 8 MiB each")
    data=[f.read_bytes() for f in paths]; req=contract(a.text,data,a.resolution,a.material,a.seed)
    spec=spec_for(a.resolution,a.material)
    from tools.download_models import plan
    from runtime.config.model_spec import validate
    spec=validate(spec);lock=selection(a.resolution,a.material)
    ctx=dict(request=req,workspace=a.workspace,environment=a.environment,profile=a.profile,adapter_sha256=wire_signature(),gpu_profile=gpu_profile(a.gpu),material_diagnostic=a.material_diagnostic)
    if a.phase=="plan" or not a.execute:
        print(json.dumps(dict(status="plan",charged=False,request=req,source=SOURCE,download=plan(spec,workers=2),
             bytes=sum(f["size"] for d in lock.values() for f in d["files"].values()),gpu=a.gpu,gpu_profile=gpu_profile(a.gpu),host_memory_request=host_memory_record(a.gpu,a.ram_gib,cap=96),timeout_s=TIMEOUT,
             startup_timeout_s=STARTUP,material_diagnostic=a.material_diagnostic),indent=2));return
    if not all((a.private_research,a.confirm_dino_rights,a.workspace,a.profile,a.run_id,a.output)): p.error("Execution requires --private-research, --confirm-dino-rights, profile, workspace, run-id and fresh output")
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,32}",a.run_id): p.error("Invalid run-id")
    if a.output.suffix.lower()!=".json": p.error("--output must be a new .json receipt")
    if any(p.exists() for p in (a.output,a.output.with_suffix(".glb"),a.output.with_name(a.output.stem+"-warm.glb"))): raise FileExistsError(a.output)
    if any(os.getenv(k) for k in ("MODAL_TOKEN_ID","MODAL_TOKEN_SECRET","MODAL_SERVER_URL","MODEL_VOLUME_NAME")):
        raise RuntimeError("Remove environment overrides; keep explicit profile and project volume")
    gate=json.loads(a.cpu_receipt.read_text(encoding="utf8")) if a.cpu_receipt else None
    if a.phase=="gpu" and not matching(gate,ctx): p.error("Pass a matching successful CPU receipt")
    if a.phase=="gpu":
        require_profile(gate,a.gpu,TRELLIS_WHEELS)
        if bool(gate.get("material_diagnostic_gate"))!=a.material_diagnostic:p.error("Matching material diagnostic gate required")
    os.environ.update(MODAL_PROFILE=a.profile,MODAL_ENVIRONMENT=a.environment)
    import modal
    if modal.Workspace.from_context().hydrate().name!=a.workspace: raise RuntimeError("Wrong workspace")
    if a.phase=="download":
        from tools.download_models import run
        import uuid
        spec=dict(spec,app_name="blip3d-"+uuid.uuid4().hex[:12])
        names={p+"-"+spec["app_name"] for p in ("download","prepare")}
        failed=True
        try: result=run(spec,workers=2);failed=False
        finally: ids=finish_download_apps(names,a.environment,failed)
        atomic_json(a.output,dict(phase="download",**ctx,result=result,app_ids=ids,release_verified=True));return
    from runtime.serving.modal_setup import model_mounts,model_volume
    from blip_worker import run_gpu,cpu_audit
    gpu=a.phase=="gpu"
    app=modal.App("blip3d-"+a.phase+"-"+a.run_id);app_id=None;failed=True;call=None
    im=image(a.gpu)
    fn=app.function(image=im,gpu=a.gpu if gpu else None,cpu=4, memory=host_memory(a.gpu,a.ram_gib,cap=96) if gpu else 4096,
            timeout=TIMEOUT if gpu else 1200,startup_timeout=STARTUP,min_containers=0,max_containers=1,
            buffer_containers=0,scaledown_window=2,retries=0,volumes=model_mounts(spec),serialized=False)(
            run_gpu if gpu else cpu_audit)
    try:
        with modal.enable_output(),app.run(environment_name=a.environment):
            app_id=app.app_id;print("APP_ID",app_id,"IMAGE_ID",im.object_id,flush=True)
            if gpu and (a.gpu==ADA or gate.get("image_id")) and gate.get("image_id")!=im.object_id:
                raise RuntimeError("CPU and GPU image IDs differ")
            args=(a.text,data,a.resolution,a.material,a.seed,req,gate["cache_fingerprint"],a.run_id,a.repeat,a.gpu,gate.get("material_diagnostic_gate")) if gpu else (a.resolution,a.material,a.gpu,a.material_diagnostic)
            try:
                called_at=time.monotonic()
                call=fn.spawn(*args);print("CALL_ID",call.object_id,flush=True)
                result=call.get(timeout=(TIMEOUT if gpu else 1200)+STARTUP+30)
                if result.get("status")!="passed": raise RuntimeError(result.get("status","Remote failure"))
                result["remote_call_wall_s"]=time.monotonic()-called_at
                failed=False
            except BaseException:
                if call is not None: call.cancel(terminate_containers=True)
                raise
    finally:
        app_id=app_id or app.app_id
        if app_id:
            released=False
            try: released=confirm_release(app_id,a.environment,failed)
            finally:
                if failed or not released:
                    atomic_json(a.output,dict(status="failed",phase=a.phase,**ctx,app_id=app_id,
                                call_id=getattr(call,"object_id",None),release_verified=released))
    if gpu:
        runs=[(a.run_id,a.output.with_suffix(".glb"),result)]
        if a.repeat==2:
            runs.append((a.run_id+"-warm",a.output.with_name(a.output.stem+"-warm.glb"),result["warm"]))
        for rid,dest,receipt in runs:
            download_volume_file(model_volume(),volume_key(f"/model-results/blip3d/{rid}/asset.glb"),dest,
                                 expected_sha256=receipt["asset"]["sha256"],max_bytes=384*1024**2,refuse_existing=True)
            for filename,info in receipt.get("material_diagnostic",{}).get("artifacts",{}).items():
                if filename not in ("pbr-sampled-material.npz","pbr-raw-voxels.npz","pbr-latents.npz"):raise ValueError("Unexpected diagnostic artifact")
                download_volume_file(model_volume(),volume_key(f"/model-results/blip3d/{rid}/{filename}"),
                    dest.with_name(dest.stem+"-"+filename),expected_sha256=info["sha256"],max_bytes=512*1024**2,refuse_existing=True)
    atomic_json(a.output,dict(result,phase=a.phase,**ctx,app_id=app_id,call_id=call.object_id,image_id=im.object_id,host_memory_request=host_memory_record(a.gpu,a.ram_gib,cap=96),release_verified=True))
    print(str(a.output))

if __name__=="__main__": main()
