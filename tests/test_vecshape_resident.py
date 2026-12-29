"""CPU-only residency contract and binary VecShape handoff regression."""
from pathlib import Path
from types import SimpleNamespace
import json
import os
import sys

import pytest

HERE=Path(__file__).resolve().parents[1]/"models"/"3d-001-wangp-pixal3d"
sys.path.insert(0,str(HERE))
from vecshape_runner import begin_child, publish_receipt, resident_weights, write_binary_ply

def test_resident_weights_fail_closed():
    class Tensor:
        dtype="torch.float32"
        def __init__(self,device="cuda",index=0):
            self.device=SimpleNamespace(type=device,index=index)
        def numel(self):
            return 3
        def element_size(self):
            return 4
    module=SimpleNamespace(parameters=lambda:iter([Tensor()]),buffers=lambda:iter([Tensor()]))
    assert resident_weights({"dit":module})=={"total_bytes":24,"modules":{"dit":{
        "parameter_bytes":12,"buffer_bytes":12,"dtypes":{"torch.float32":24}}}}
    module.buffers=lambda:iter([Tensor("cpu",None)])
    with pytest.raises(RuntimeError,match="non-CUDA"):
        resident_weights({"dit":module})

def test_child_is_explicit_and_atomic(tmp_path):
    with pytest.raises(ValueError):
        begin_child(["gpu"])
    target=tmp_path/"receipt.json"
    publish_receipt(target,{"status":"passed"})
    assert json.loads(target.read_text())=={"status":"passed"}
    assert not target.with_suffix(".json.tmp").exists()

def test_binary_layout_and_float32_gate(tmp_path):
    np=pytest.importorskip("numpy")
    vertices=np.array([[0.1,-0.2,0.],[0.,1.,0.],[-1.,0.,0.],[0.,0.,1.],[99.,99.,99.],[0.,1.,0.]],np.float32)
    faces=np.array([[3,0,2],[3,5,0],[2,1,3]],np.int32)
    mesh=SimpleNamespace(vertices=vertices.astype(np.float64),faces=faces)
    path=tmp_path/"shape.ply"
    info=write_binary_ply(mesh,path)
    header,raw=path.read_bytes().split(b"end_header\n",1)
    assert b"format binary_little_endian 1.0" in header
    assert b"element vertex 5" in header
    assert info["faces"]==3 and info["vertices"]==5
    vals=np.frombuffer(raw[:60],"<f4").reshape(-1,3)
    records=np.frombuffer(raw[60:],dtype=[("count","u1"),("indices","<i4",(3,))])
    assert (records["count"]==3).all()
    assert np.array_equal(vals[records["indices"]],vertices[faces])
    mesh.vertices[0,0]=0.12345678901234567
    with pytest.raises(ValueError,match="float32"):
        write_binary_ply(mesh,path)
    mesh.vertices=vertices
    mesh.faces=faces.copy(); mesh.faces[0,0]=-1
    with pytest.raises(ValueError,match="index"):
        write_binary_ply(mesh,path)

@pytest.mark.skipif(not os.getenv("WANGP_NATIVE_SOURCE"),reason="Optional pinned source fixture")
def test_exact_native_reader(tmp_path):
    np=pytest.importorskip("numpy")
    torch=pytest.importorskip("torch")
    native=os.environ["WANGP_NATIVE_SOURCE"]
    sys.path.insert(0,native)
    from shared.mesh3d.formats import read_obj,read_ply
    vertices=np.array([[0.1,-0.2,0.],[0.,1.,0.],[-1.,0.,0.],[0.,0.,1.],[99.,99.,99.],[0.,1.,0.]],np.float32)
    faces=np.array([[3,0,2],[3,5,0],[2,1,3]],np.int32)
    mesh=SimpleNamespace(vertices=vertices.astype(np.float64),faces=faces)
    obj=tmp_path/"mesh.obj"
    ply=tmp_path/"mesh.ply"
    # Pinned upstream VecShape Mesh.save_obj body.
    with obj.open("w",encoding="ascii") as stream:
        np.savetxt(stream,mesh.vertices,fmt="v %.9g %.9g %.9g")
        np.savetxt(stream,mesh.faces+1,fmt="f %d %d %d")
    write_binary_ply(mesh,ply)
    old,new=read_obj(obj),read_ply(ply)
    assert torch.equal(old.vertices,new.vertices)
    assert torch.equal(old.faces,new.faces)
    assert torch.equal(new.vertices[new.faces],torch.from_numpy(vertices[faces]))


def test_nvml_attribution_requires_kernel_outer_pid():
    from vecshape_runner import mapped_nvml_process
    items=[SimpleNamespace(pid=17,usedGpuMemory=123),SimpleNamespace(pid=30017,usedGpuMemory=456)]
    # The prior Modal failure exposes [17] only; never use an equal numeric host PID.
    assert mapped_nvml_process(items,[17],17)["status"]=="unavailable"
    assert mapped_nvml_process(items,[30017,17],17)=={
        "status":"measured","nvml_pid":30017,"used_gpu_bytes":456,"nspid":[30017,17]}
    assert mapped_nvml_process(items,[30017,18],17)["status"]=="unavailable"
    assert mapped_nvml_process(items+[items[1]],[30017,17],17)["status"]=="unavailable"
