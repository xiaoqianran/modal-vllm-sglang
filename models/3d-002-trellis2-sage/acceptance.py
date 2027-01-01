"""Private, bounded native TRELLIS.2 / SageAttention evaluation."""
import argparse
import json
import os
from pathlib import Path
import shlex
import sys
import time

HERE=Path(__file__).resolve().parent
BASE=HERE.parent/"3d-001-wangp-pixal3d"
sys.path[:0]=[str(HERE.parents[1]),str(BASE)]
from sage_runner import check_profile_gate,profiles_for,SOURCE,SETTINGS,image_info,env_only,preflight,run_gpu
from runtime.utils.files import atomic_json,read_json,download_volume_file
from runtime.config.model_spec import validate
from runtime.config.storage import volume_key
from runtime.utils.outputs import validate_path_component
from runtime.serving.mesh_gpu import PRO,ADA,GPUS,TRELLIS_WHEELS,gpu_profile,cache_env,tool_install_commands,require_profile,host_memory,host_memory_record

WHEELS=(
 "https://github.com/deepbeepmeep/kernels/releases/download/Flash2/flash_attn-2.8.3%2Bcu130torch2.10-cp311-cp311-linux_x86_64.whl#sha256=a90060d3a96a3f85852940af13522433867529ed66f047c25d1391aace3bb998",
 "https://github.com/deepbeepmeep/SageGP/releases/download/v2.2.0-linux.cg1/sageattention-2.2.0%2Bcu130torch2.10.0.cg1-cp311-cp311-linux_x86_64.whl#sha256=5a85ec49946ac7d1c7a261e3a833d085d90c7d1ce3a7ec09c7377b8389e2069c",
 "https://github.com/PozzettiAndrea/cuda-wheels/releases/download/cumesh-latest/cumesh-0.0.1%2Bcu130torch2.10-cp311-cp311-manylinux_2_35_x86_64.whl#sha256=0c02bce80aae8681abaa5d50ab3816c7bf226a7c93db1626353967eefc3a9d02",
 "https://github.com/PozzettiAndrea/cuda-wheels/releases/download/flex_gemm-latest/flex_gemm-1.0.0%2Bcu130torch2.10-cp311-cp311-manylinux_2_34_x86_64.manylinux_2_35_x86_64.whl#sha256=481d251b6a82c5b20d2d6a9bb4d007198fe35294068e391fc9a0e135c9fd242b",
 "https://github.com/PozzettiAndrea/cuda-wheels/releases/download/o_voxel-latest/o_voxel-0.0.1%2Bcu130torch2.10-cp311-cp311-manylinux_2_34_x86_64.manylinux_2_35_x86_64.whl#sha256=1db8c396f2c042a2da58c5a24cdf289c2a4ce24a5417c2805507567b07c03b51",
 "https://github.com/PozzettiAndrea/cuda-wheels/releases/download/nvdiffrast-latest/nvdiffrast-0.4.0%2Bcu130torch2.10-cp311-cp311-manylinux_2_34_x86_64.manylinux_2_35_x86_64.whl#sha256=9066d1ea8f162f3b8f2661f25bce29e10c34310ee04de633b5c71decfbcd9d9a",
)

def build_image(export_ab=False, xatlas_only=False,gpu=PRO):
    from uv_atlas import install_command
    extra = [(HERE/n,"/opt/"+n) for n in ("export_pair.py","export_quality.py")] + [(BASE/"uv_atlas.py","/opt/uv_atlas.py")] if export_ab else []
    from runtime.serving.modal_setup import runtime_image
    return runtime_image("debian_slim",python_version="3.11",uv_packages=["uv"],
        apt_packages=["git","libgl1","libglib2.0-0","build-essential","pkg-config"],
        commands=[
            "uv pip install --system --only-binary=:all: --index-url https://download.pytorch.org/whl/cu130 torch==2.10.0 torchvision==0.25.0",
            "printf '%s\\n' 'torch==2.10.0' 'torchvision==0.25.0' 'triton==3.6.0' >/tmp/trellis-constraints.txt && uv pip install --system --constraint /tmp/trellis-constraints.txt transformers==4.57.3 imageio imageio-ffmpeg tqdm easydict opencv-python-headless numpy scipy trimesh pillow kornia timm safetensors packaging psutil ninja zstandard",
            "uv pip install --system --no-deps --require-hashes "+" ".join(shlex.quote(w) for w in WHEELS),
            "git init /opt/fast-trellis2 && cd /opt/fast-trellis2 && git remote add origin https://github.com/Archerkattri/fast-trellis2.git && git fetch --depth 1 origin "+SOURCE+" && git checkout --detach FETCH_HEAD && test $(git rev-parse HEAD) = "+SOURCE,
            "uv pip install --system --constraint /tmp/trellis-constraints.txt plyfile einops && uv pip check --system",
        ]+([install_command()] if export_ab and not xatlas_only else [])+tool_install_commands(gpu),env={"HF_HUB_OFFLINE":"1","TRANSFORMERS_OFFLINE":"1","PYTHONUNBUFFERED":"1",
            "ATTN_BACKEND":"flash_attn","SPARSE_CONV_BACKEND":"flex_gemm","PYTHONPATH":"/opt/fast-trellis2",**cache_env(gpu,"trellis2")},
        files=[(HERE/"sage_runner.py","/opt/sage_runner.py"),(BASE/"wangp_runner.py","/opt/wangp_runner.py")]+extra)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--phase",choices=["env","cpu","gpu"],required=True)
    p.add_argument("--gpu",choices=GPUS,default=PRO,help="L40S candidate, unchanged full-quality workload may exceed VRAM")
    p.add_argument("--ram-gib",type=int,choices=(16,32),help="Soft host RAM request; fixed 64 GiB hard cap")
    p.add_argument("--engine",choices=("native","sage","ab"),help="Run native FlashAttention only, Sage only, or both sequentially. Default: historical A/B; export experiments use Sage.")
    p.add_argument("--experiment",choices=("attention","export-uv","export-xatlas","export-cpu-finish"),default="attention")
    p.add_argument("--material-diagnostic",action="store_true",help="Opt-in raw voxel and sample-hit capture; native exporter only")
    p.add_argument("--profile",required=True)
    p.add_argument("--workspace",required=True)
    p.add_argument("--environment",default="main")
    p.add_argument("--image",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--run-id",required=True)
    p.add_argument("--preflight",type=Path)
    p.add_argument("--execute",action="store_true")
    a=p.parse_args()
    validate_path_component(a.run_id)
    export_ab = a.experiment!="attention"
    defer_cpu = a.experiment=="export-cpu-finish"
    xatlas_only = a.experiment in ("export-xatlas","export-cpu-finish")
    if a.material_diagnostic and export_ab:p.error("Material diagnostic requires native export")
    try: profiles=profiles_for(a.engine,export_ab)
    except ValueError as exc: p.error(str(exc))
    data=a.image.read_bytes(); info=image_info(data)
    spec=validate(read_json(HERE/"model.candidate.json")); lock=read_json(HERE/"weight-lock.json")
    if not a.execute:
        print(json.dumps({"status":"plan","gpu_profile":gpu_profile(a.gpu),"host_memory_request":host_memory_record(a.gpu,a.ram_gib),"input":info,"settings":SETTINGS,"phase":a.phase,"experiment":a.experiment,
                          "generator_profiles":profiles,"material_diagnostic":a.material_diagnostic,
                          "uv_backends":["xatlas","sprint3d"] if a.experiment=="export-uv" else ["xatlas"],"defer_cpu_finish":defer_cpu}));return
    recovery=a.output.with_suffix(a.output.suffix+".remote.json")
    if a.output.exists() or recovery.exists(): raise FileExistsError(a.output)
    if any(os.getenv(k) for k in ("MODAL_TOKEN_ID","MODAL_TOKEN_SECRET","MODAL_SERVER_URL")):
        raise RuntimeError("Remove token overrides")
    os.environ.update(MODAL_PROFILE=a.profile,MODAL_ENVIRONMENT=a.environment)
    import modal
    from runtime.serving.modal_setup import model_mounts,model_volume
    if modal.Workspace.from_context().hydrate().name!=a.workspace: raise RuntimeError("Wrong workspace")
    gpu=a.phase=="gpu"
    cpu=a.phase=="cpu"
    gate=read_json(a.preflight) if gpu and a.preflight else None
    if gpu and (not gate or gate["status"]!="passed" or gate["input"]!=info or gate["settings"]!=SETTINGS
                or gate["environment_gate"]["source"]!=SOURCE or gate.get("workspace")!=a.workspace
                or gate.get("environment")!=a.environment or gate.get("gpu_tested") is not False
                or bool(gate.get("material_diagnostic"))!=a.material_diagnostic
                or bool(gate.get("export_gate"))!=export_ab
                or gate.get("export_gate",{}).get("xatlas_only",False)!=xatlas_only
                or gate.get("export_gate",{}).get("cpu_finish",False)!=defer_cpu):
        raise RuntimeError("Matching CPU gate required")
    if gpu:
        check_profile_gate(gate,profiles)
        require_profile(gate,a.gpu,TRELLIS_WHEELS+(("sageattention",) if "sage" in profiles else ()))
    app=modal.App("trellis2-sage-"+a.phase+"-"+a.run_id)
    image=build_image(export_ab,xatlas_only,a.gpu)
    fn=app.function(image=image,gpu=a.gpu if gpu else None,cpu=8 if gpu else 2,
        memory=host_memory(a.gpu,a.ram_gib) if gpu else 8192,timeout=900 if gpu else 300,startup_timeout=240 if gpu else 300,
        min_containers=0,max_containers=1,buffer_containers=0,retries=0,scaledown_window=2,
        single_use_containers=True,volumes=model_mounts(spec) if gpu or cpu else {},serialized=False)(
        run_gpu if gpu else preflight if cpu else env_only)
    from bounded_app import bounded_run
    with modal.enable_output(),bounded_run(app,a.output,environment_name=a.environment):
        print("APP_ID",app.app_id,"IMAGE_ID",image.object_id,flush=True)
        if gpu and gate.get("image_id") and gate["image_id"]!=image.object_id: raise RuntimeError("Image changed after CPU gate")
        call=fn.spawn(a.run_id,data,spec,lock,gate,a.engine,a.gpu) if gpu else fn.spawn(data,spec,lock,export_ab,xatlas_only,a.engine,a.gpu,defer_cpu,a.material_diagnostic) if cpu else fn.spawn(a.gpu,a.engine)
        print("CALL_ID",call.object_id,flush=True)
        try: result=call.get(timeout=1140 if gpu else 600)
        except BaseException:
            call.cancel(terminate_containers=True);raise
        result.update(image_id=image.object_id,host_memory_request=host_memory_record(a.gpu,a.ram_gib),app_id=app.app_id,call_id=call.object_id,workspace=a.workspace,environment=a.environment)
    if gpu:
        result.update(run_id=a.run_id,delivery_status="pending")
        atomic_json(recovery,result)
        started=time.perf_counter()
        for name,sha in result["artifacts"].items():
            download_volume_file(model_volume(),volume_key(f"/model-results/trellis2-sage/{a.run_id}/{name}"),
                a.output.parent/(a.run_id+"-"+name),expected_sha256=sha,refuse_existing=True,max_bytes=512*1024*1024)
        result.update(delivery_status="verified",artifact_download_seconds=time.perf_counter()-started)
        atomic_json(recovery,result)
    atomic_json(a.output,result);print(json.dumps(result))
    if result.get("status")=="candidate_rejected": raise SystemExit("Export candidate rejected; artifacts retained")
if __name__=="__main__":main()
