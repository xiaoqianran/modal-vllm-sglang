"""Shared WanGP image recipe and immutable CPU gate; safe to import from model-specific CLIs."""
from pathlib import Path
import shlex

from wangp_runner import SOURCE
from runtime.utils.files import read_json

HERE = Path(__file__).resolve().parent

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

def build_image(specpath,uv_backend,shape_backend,gpu="RTX-PRO-6000"):
    from runtime.serving.mesh_gpu import cache_env,tool_install_commands
    from runtime.serving.modal_setup import runtime_image
    return runtime_image("debian_slim",python_version="3.11",uv_packages=["uv"],
        apt_packages=["git","ffmpeg","libgl1","libglib2.0-0","libportaudio2","libsndfile1","build-essential","pkg-config"],
        commands=image_commands(uv_backend,shape_backend)+tool_install_commands(gpu),env={"HF_HUB_OFFLINE":"1","TRANSFORMERS_OFFLINE":"1","PYTHONUNBUFFERED":"1",**cache_env(gpu,"wangp")},
        files=[(specpath,"/opt/wangp-spec.json"),(HERE/"wangp_runner.py","/opt/wangp_runner.py"),(HERE/"uv_atlas.py","/opt/uv_atlas.py"),(HERE/"vecshape_runner.py","/opt/vecshape_runner.py"),
               (HERE/"supra_speedups.py","/opt/supra_speedups.py"),(HERE/"resident_3d.py","/opt/resident_3d.py")])

