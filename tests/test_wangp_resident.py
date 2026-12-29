"""Offline gates. These tests are not GPU acceptance."""
import json
from pathlib import Path
import struct
import sys
from types import SimpleNamespace as NS

import pytest

HERE=Path(__file__).resolve().parents[1]/"models/3d-001-wangp-pixal3d"
sys.path.insert(0,str(HERE))
import resident_3d as r

def test_defaults_and_reserve():
    assert r.resolve_policy("vecshape",None)=="resident"
    assert r.resolve_policy("pixal3d",None)=="staged"
    assert r.resolve_policy("vecshape","staged")=="staged"
    with pytest.raises(ValueError): r.resolve_policy("pixal3d","resident")
    r.admit(r.HEADROOM+5000,5000)
    with pytest.raises(RuntimeError,match="Not falling back"): r.admit(r.HEADROOM+4999,5000)

def test_file_inventory_excludes_unused_weights():
    lock=json.loads((HERE/"weight-lock.vecshape.json").read_text())
    selected=sum(lock[k][n]["size"] for k,ns in r.FILES.items() for n in ns)
    assert (63.28 < selected/r.GIB < 63.30)
    assert not any("pixal" in n or "rembg" in n for ns in r.FILES.values() for n in ns)

def test_header_inventory_and_gap(tmp_path,monkeypatch):
    n="direct3d_v3_bf16.safetensors"; monkeypatch.setattr(r,"FILES",{"x":[n]})
    def write(a):
        h=json.dumps({"stage512.a":{"dtype":"BF16","data_offsets":[0,8]},
                      "stage1536.b":{"dtype":"BF16","data_offsets":[a,12]}}).encode()
        (tmp_path/n).write_bytes(struct.pack("<Q",len(h))+h+b"a"*12)
    write(8); plan=r.checkpoint_plan({"x":tmp_path})
    assert (plan["all_payload_bytes"],plan["selected_payload_bytes"])==(12,8)
    write(9)
    with pytest.raises(ValueError):r.checkpoint_plan({"x":tmp_path})

def test_profile_scoped_and_does_not_change_precision():
    calls=[]
    old=lambda pipe,*a,**kw:calls.append(kw)
    wgp=NS(offload=NS(profile=old))
    p={k:NS() for k in r.EXPECTED["supratex_texture"]}
    p["text_encoder"].embed_tokens=NS(_mm_on_cpu=True)
    with r._whole_profile(wgp,"supratex_texture"):
        wgp.offload.profile(p,convertWeightsFloatTo="original",loras=["material_transformer"])
    kw,=calls
    assert wgp.offload.profile is old
    assert kw["convertWeightsFloatTo"]=="original" and kw["loras"]==["material_transformer"]
    assert not p["text_encoder"].embed_tokens._mm_on_cpu
    assert kw["budgets"]==0 and kw["inPlaceWeights"] is False
    assert all(x=="*" for x in kw["coTenantsMap"].values())
    with pytest.raises(RuntimeError):
        with r._whole_profile(wgp,"direct3d_v3"):
            wgp.offload.profile({})
    assert wgp.offload.profile is old

def test_both_parameters_and_buffers_reject_cpu_mapped_or_quantized():
    class T:
        def __init__(self,dev="cuda",mapped=False,quant=False):
            self.device=NS(type=dev,index=0);self._mm_mapped=mapped;self.is_quantized=quant;self.dtype="bf16"
        def numel(self):return 4
        def untyped_storage(self):return NS(data_ptr=lambda:10,nbytes=lambda:8)
    for t in [T("cpu"),T(mapped=True),T(quant=True)]:
        with pytest.raises(RuntimeError):
            r.inventory({"m":NS(named_parameters=lambda:[("w",T())], named_buffers=lambda:[("bad",t)])})
    t=T(); assert r.inventory({"m":NS(named_parameters=lambda:[("w",t)],named_buffers=lambda:[("alias",t)])})=={"m":{"bf16":8}}

def test_no_success_on_child_exit_or_missing_driver_evidence(tmp_path):
    p=tmp_path/"r.json"; live=NS(poll=lambda:None)
    p.write_text(json.dumps({"status":"passed","resident":{"total_bytes":1}}))
    with pytest.raises(RuntimeError,match="Per-PID"):r.wait_shape(live,p,timeout=1)
    with pytest.raises(RuntimeError,match="exited"):r.wait_shape(NS(poll=lambda:0,returncode=0),p,timeout=1)
    obj=json.loads(p.read_text()); obj["process_gpu_memory"]={"status":"measured","used_gpu_bytes":123}
    p.write_text(json.dumps(obj)); assert r.wait_shape(live,p,timeout=1)==obj



def test_physical_memory_not_mmgp_shadow(monkeypatch):
    monkeypatch.setattr(r.subprocess,"check_output",lambda cmd,**kw:"97900, 81920, 15980")
    assert r.driver_memory()=={"total_bytes":97900<<20,"free_bytes":80*r.GIB,"used_bytes":15980<<20}
    monkeypatch.setattr(r.subprocess,"check_output",lambda *a,**kw:"2, 10, 1")
    with pytest.raises(RuntimeError): r.driver_memory()

def test_pinned_header_estimate_matches_selection():
    pinned=json.loads((HERE/"RESIDENT-WEIGHTS.json").read_text())
    expected={group+"/"+file for group,files in r.FILES.items() for file in files}
    assert set(pinned["files"])==expected
    assert sum(v["estimated_active_bytes"] for v in pinned["files"].values())==pinned["estimated_active_bytes"]==57_385_090_324
    assert pinned["files"]["model/direct3d_v3_bf16.safetensors"]["unused_stage_bytes"]==3_041_828_778
