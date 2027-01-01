"""Local resource/architecture/CPU handoff contracts; no Modal invocation."""
from pathlib import Path
import hashlib
import importlib.util
import json
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from PIL import Image
from runtime.serving import mesh_gpu as m
from runtime.refiners3d import common,images

ROOT=Path(__file__).resolve().parents[1]
DIRECT=ROOT/"models/3d-001-wangp-pixal3d"
TRELLIS=ROOT/"models/3d-002-trellis2-sage"
BLIP=ROOT/"models/3d-003-blip3d"


def test_hardware_ram_and_arch_identity():
    assert m.gpu_profile(m.PRO)["capability"]==[12,0]
    assert m.gpu_profile(m.ADA)["capability"]==[8,9]
    assert m.gpu_profile(m.ADA)["qualification"]=="unverified-sm89-candidate"
    assert m.host_memory(m.PRO)==(32768,65536)
    assert m.host_memory(m.ADA)==(16384,65536)
    assert m.host_memory(m.ADA,32,cap=96)==(32768,98304)
    with pytest.raises(ValueError):m.host_memory(m.ADA,8)
    m.assert_target(m.ADA,"NVIDIA L40S",(8,9))
    with pytest.raises(RuntimeError):m.assert_target(m.ADA,"NVIDIA L40S",(12,0))
    assert m.compatible_sass([75,80,86,89,90,120],m.gpu_profile(m.ADA))==[80,86,89]
    assert m.sass_arches("file.sm_89.cubin sm_90a sm_120a sm_80")==[80,89]
    assert m.tool_install_commands(m.PRO)==[]
    assert m.CUOBJDUMP_SHA in m.tool_install_commands(m.ADA)[0]
    assert m.cache_env(m.PRO,"test")=={}
    assert m.cache_env(m.ADA,"test")["TORCH_CUDA_ARCH_LIST"]=="8.9"


def test_cpu_gate_cannot_be_faked_by_gpu_label():
    m.require_profile({},m.PRO)
    with pytest.raises(RuntimeError):m.require_profile({},m.ADA)
    profile=m.gpu_profile(m.ADA)
    with pytest.raises(RuntimeError):m.require_profile({"gpu_profile":profile},m.ADA)
    m.require_profile({"gpu_profile":profile,"native_architecture_gate":{"profile":profile,
                        "status":"binary-compatible-candidate","packages":{"checked":{"compatible":[89]}}}},m.ADA)


def test_audit_checks_each_required_binary_not_only_package(tmp_path,monkeypatch):
    pkg="cumesh"
    files=["cumesh/_C.cpython-311-x86_64-linux-gnu.so","cumesh/_cubvh.cpython-311-x86_64-linux-gnu.so"]
    for name in files:
        p=tmp_path/name;p.parent.mkdir(exist_ok=True);p.touch()
    monkeypatch.setitem(sys.modules,"torch",SimpleNamespace(_C=SimpleNamespace(_cuda_getArchFlags=lambda:"sm_80 sm_90")))
    monkeypatch.setattr(m,"distribution",lambda _:SimpleNamespace(files=files,locate_file=lambda x:tmp_path/x,version="test"))
    monkeypatch.setattr(m.subprocess,"run",lambda argv,**kw:SimpleNamespace(stdout="file.sm_89.elf" if "_C." in argv[-1] else "file.sm_120.elf"))
    with pytest.raises(RuntimeError,match="_cubvh"):
        m.audit_native_wheels(m.ADA,[pkg])
    monkeypatch.setattr(m.subprocess,"run",lambda *a,**k:SimpleNamespace(stdout="file.sm_89.elf"))
    evidence=m.audit_native_wheels(m.ADA,[pkg])
    assert evidence["packages"][pkg]["compatible"]==[89]


def test_precompiled_cubvh_targets_distinct_arch_and_shared_weights():
    for gpu,arch in ((m.PRO,"12.0"),(m.ADA,"8.9")):
        with patch("runtime.serving.modal_setup.runtime_image") as builder:
            images.image_for("ultrashape",gpu)
        recipe=builder.call_args.kwargs
        assert any("TORCH_CUDA_ARCH_LIST="+arch in s and "pip wheel" in s for s in recipe["commands"])
        assert any(m.CUOBJDUMP_SHA in s for s in recipe["commands"])==(gpu==m.ADA)
    for model in common.MODELS:
        before,after=common.plan(model,m.PRO),common.plan(model,m.ADA)
        assert before["weights"]==after["weights"] and before["quality"]==after["quality"]
        assert common.fingerprint(model,m.PRO)!=common.fingerprint(model,m.ADA)


def test_real_wheels_have_hashed_ada_compatible_fatbins():
    report=json.loads((ROOT/"docs/3d-l40s-wheel-evidence.json").read_text(encoding="utf8"))
    assert len(report["wheels"])==8
    for w in report["wheels"]:
        assert len(w["sha256"])==64 and w["bytes"]>0 and w["ada_compatible_objects"]
        assert m.compatible_sass([int(x[3:]) for x in w["observed_sass"] if x[3:].isdigit()],m.gpu_profile(m.ADA))


def test_host_sampler_has_per_stage_and_cgroup_peaks(monkeypatch):
    counter=[0]
    def snap():
        counter[0]+=1
        return {"cgroup_current_bytes":counter[0],"process_rss_bytes":counter[0]+10}
    monkeypatch.setattr(m,"_host_snapshot",snap)
    @m.measure_host_memory
    def work():
        m.host_stage("weights");m.host_stage("generate");return {"status":"passed"}
    result=work()["host_memory"]
    assert {"startup","weights","generate"}<=set(result["sampled_stages"])
    assert result["overall"]["cgroup_current_bytes"]>=result["sampled_stages"]["weights"]["cgroup_current_bytes"]


def test_hi3d_observation_preserves_native_adaptation():
    from runtime.refiners3d.worker import observe_hi3d_resolutions
    def adaptive(v,f,r,b):
        return list(range(5)),SimpleNamespace(resolution=182 if r==192 else r)
    module=SimpleNamespace(adaptive_voxels=adaptive)
    with observe_hi3d_resolutions(module) as passes:
        for r in (64,128,192):module.adaptive_voxels(None,None,r,110000)
    assert passes[-1]["actual_surface"]==1456 and passes[-1]["requested_structure"]==192
    assert module.adaptive_voxels is adaptive


def test_ada_plans_keep_quality_and_cache_identity(tmp_path):
    import struct
    png=tmp_path/"reference.png";im=Image.new("RGBA",(64,64),(0,0,0,0));im.paste((10,20,30,255),(8,8,56,56));im.save(png)
    doc={"asset":{"version":"2.0"},"meshes":[{"primitives":[{"attributes":{"POSITION":1},"indices":0}]}],"accessors":[{"count":3},{"count":3}]}
    raw=json.dumps(doc).encode();raw+=b" "*(-len(raw)%4)
    mesh=tmp_path/"mesh.glb";mesh.write_bytes(struct.pack("<4sIII4s",b"glTF",2,20+len(raw),len(raw),b"JSON")+raw)
    output=tmp_path/"receipt.json"
    common_args=["--phase","gpu","--profile","offline","--workspace","offline","--run-id","free","--output",str(output)]
    commands=[
      ([str(DIRECT/"direct3d_geometry.py"),"--image",str(png),"--mesh",str(mesh),*common_args],"settings"),
      ([str(TRELLIS/"acceptance.py"),"--image",str(png),"--engine","sage","--experiment","export-cpu-finish",*common_args],"settings"),
      ([str(BLIP/"acceptance.py"),"--image",str(png)],"request"),
      (["-m","runtime.refiners3d.cli","hi3d"],"quality"),
      (["-m","runtime.refiners3d.cli","ultrashape"],"quality"),
    ]
    for args,field in commands:
        pro=json.loads(subprocess.check_output([sys.executable,*args],cwd=ROOT,text=True))
        ada=json.loads(subprocess.check_output([sys.executable,*args,"--gpu","L40S"],cwd=ROOT,text=True))
        assert pro["gpu_profile"]["gpu"]==m.PRO and ada["gpu_profile"]["gpu"]==m.ADA
        assert pro[field]==ada[field]
        assert ada["host_memory_request"]["request_mib"]==16384
        assert pro["host_memory_request"]["request_mib"]==32768
    assert not output.exists()


def test_split_cpu_exact_pixels_and_geometry_same_payload(monkeypatch):
    np=pytest.importorskip("numpy");pytest.importorskip("cv2");pytest.importorskip("trimesh")
    monkeypatch.syspath_prepend(str(TRELLIS))
    from export_pair import finish_host_payload,Timer
    shape=(64,64);rng=np.random.default_rng(1)
    payload={"positions":np.array([[0,0,0],[1,0,0],[0,1,0]],np.float32),"normals":np.tile([0.,0.,1.],(3,1)).astype(np.float32),
             "faces":np.array([[0,1,2]],np.int32),"uv":np.array([[0,0],[1,0],[0,1]],np.float32),
             "color":rng.integers(0,256,(*shape,3),dtype=np.uint8),"alpha":np.full(shape,255,np.uint8),
             "rough":rng.integers(0,256,shape,dtype=np.uint8),"metal":rng.integers(0,256,shape,dtype=np.uint8),"mask":np.ones(shape,bool)}
    payload["mask"][18:43,20:40]=False
    original=payload["positions"].copy()
    timer=Timer({},lambda:None)
    asset_a,(_,_,maps_a),_=finish_host_payload(payload,timer,{},parallel=False)
    asset_b,(_,_,maps_b),_=finish_host_payload(payload,timer,{},parallel=True)
    assert all(np.array_equal(a,b) for a,b in zip(maps_a,maps_b))
    assert np.array_equal(asset_a.vertices,asset_b.vertices)
    assert np.array_equal(asset_a.faces,asset_b.faces)
    assert np.array_equal(asset_a.visual.uv,asset_b.visual.uv)
    assert np.array_equal(payload["positions"],original)


def test_cpu_finish_requires_verified_gpu_release(tmp_path,monkeypatch):
    monkeypatch.syspath_prepend(str(TRELLIS))
    spec=importlib.util.spec_from_file_location("isolated_cpu_finish",TRELLIS/"cpu_finish.py")
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    receipt=tmp_path/"gpu.json"
    receipt.write_text(json.dumps({"status":"gpu_stage_passed","app_id":"ap-own","cpu_finish":{"mode":"xatlas_deferred_lossless"}}))
    receipt.with_suffix(".json.release.json").write_text(json.dumps({"app_id":"ap-own","release_verified":False,"state":"ephemeral","owned_count":1}))
    with pytest.raises(RuntimeError,match="verified stopped"):
        module.finish(receipt,tmp_path/"missing.npz",tmp_path/"final.glb",tmp_path/"report.json")



def test_nvml_device_used_is_separate_from_process_ram(monkeypatch):
    class FakeNVML:
        def __init__(self):self.closed=False
        def nvmlInit_v2(self):return 0
        def nvmlDeviceGetCount_v2(self,n):n._obj.value=1;return 0
        def nvmlDeviceGetHandleByIndex_v2(self,i,h):h._obj.value=123;return 0
        def nvmlDeviceGetMemoryInfo(self,h,m):
            m._obj.total,m._obj.free,m._obj.used=100,60,40
            return 0
        def nvmlShutdown(self):self.closed=True;return 0
    lib=FakeNVML()
    monkeypatch.setattr(m.ctypes,"CDLL",lambda _:lib)
    with m.HostMemorySampler() as sampler:
        sampler.stage("load")
    proof=sampler.report()
    assert proof["nvml_status"]=="active" and lib.closed
    assert proof["sampled_stages"]["load"]["nvml_device_used_bytes"]==40
    assert proof["overall"]["nvml_device_total_bytes"]==100

def test_direct_l40s_measured_scope_and_resource_proof():
    # Historical evidence is intentionally not a synthetic universal pass or
    # runtime authorization: preserve its exact tested source and constraints.
    a=json.loads((ROOT/"docs/3d-direct3d-l40s-acceptance.json").read_text(encoding="utf8"))
    assert a["source_commit"]=="dc018de981b73742087ce62b7e8e1bc614b192e0"
    assert a["actual_passes"]==[512,1024,1536]
    assert a["settings"]["precision"]=="BF16" and a["settings"]["steps_per_pass"]==15
    v=a["l40s"];p=a["pro"];q=a["quality"];measured=v["measurements"]
    assert v["gpu"]=="NVIDIA L40S, 8.9"
    assert v["image_id"]==a["cpu"]["image_id"]
    assert a["cpu"]["release"]["state"]==v["release"]["state"]=="stopped"
    assert a["cpu"]["release"]["owned_count"]==v["release"]["owned_count"]==0
    assert measured["resident_before"]==measured["resident_after"]
    assert measured["native_attention_smoke"]["passed"]
    assert v["glb"]["mesh_definition_triangles"]==p["glb"]["mesh_definition_triangles"]==4_000_000
    assert q["candidate"]["sha256"]==v["glb"]["sha256"]!=p["glb"]["sha256"]==q["base"]["sha256"]
    assert q["sample_count_per_mesh"]==100000
    assert min(q[k]["fraction_within_1pct"] for k in ("base_to_candidate","candidate_to_base"))>.99
    host=measured["host_memory"]["overall"];ram=measured["host_memory_request"]
    assert ram["request_mib"]<<20 < host["cgroup_current_bytes"] < ram["hard_cap_mib"]<<20
    assert host["cgroup_limit_bytes"]==ram["hard_cap_mib"]<<20
    assert measured["host_memory"]["nvml_status"]=="active"
    assert host["nvml_device_used_bytes"]>measured["torch_allocated_peak_bytes"]
    assert measured["total_seconds"]>p["measurements"]["total_seconds"]
    assert measured["total_seconds"]*a["pricing"]["l40s_per_second_usd"]<p["measurements"]["total_seconds"]*a["pricing"]["pro6000_per_second_usd"]
