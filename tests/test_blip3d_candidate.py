"""Offline with small in-memory fixtures. No weight, GPU, Modal RPC or account."""
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

BASE = Path(__file__).resolve().parents[1]
DIR = BASE / "models" / "3d-004-blip3d"
sys.path.insert(0,str(DIR))
import blip_contract as bc
# Sibling candidates also have acceptance.py; avoid shadowing imports during suite collection.
import importlib.util
def load(name,file):
    spec=importlib.util.spec_from_file_location(name,DIR/file)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
entry=load("blip_acceptance_test_module","acceptance.py")


@pytest.mark.parametrize("r,m,stages,total",[
    (512,"geometry",2,18944991670),(512,"pbr",3,27704185064),
    (1024,"geometry",3,21586394140),(1024,"pbr",4,24316523156)])
def test_native_scope(r,m,stages,total):
    lock=bc.selection(r,m);model=lock["model"]["files"];spec=bc.spec_for(r,m)
    assert len([p for p in model if p.endswith(".safetensors")])==stages
    assert all(len(v["revision"])==40 for v in lock.values())
    assert sum(f["size"] for d in lock.values() for f in d["files"].values())==total
    assert spec["components"]["dino"]["model"].startswith("facebook/")
    assert all(("sha256" in f)^("git_blob_id" in f) for d in lock.values() for f in d["files"].values())


@pytest.mark.parametrize("text,images,res,mode,seed", [
  (None, [], 1024, "pbr", 0), ("chair",[b"x"],512,"pbr",0),(" ",[],512,"pbr",0),
  (None,[b"x"]*5,512,"pbr",0),("x",[],1023,"pbr",0),("x",[],512,"pbr",-1)])
def test_bad_requests(text,images,res,mode,seed):
    with pytest.raises(ValueError): bc.contract(text,images,res,mode,seed)


def test_native_prep_dispatch(tmp_path):
    from PIL import Image
    d=tmp_path/"a.png";Image.new("RGB",(64,64)).save(d)
    data=d.read_bytes()
    with pytest.raises(ValueError): bc.contract(None,[data]*2,1024,"pbr",42)
    other=tmp_path/"b.png";Image.new("RGB",(64,64),"navy").save(other)
    assert bc.contract(None,[data,other.read_bytes()],1024,"pbr",42)["input_type"]=="multiview"
    p=MagicMock();w=load("blip_worker_dispatch","blip_worker.py")
    w.generate(p,None,[str(d)],1024,"pbr",24)
    assert p.prep_render.call_args_list[1].kwargs=={"dino_size":1024}
    p.reset_mock();w.generate(p,None,["a","b","c","d"],1024,"pbr",7)
    p.prep_renders.assert_called_once_with(["a","b","c","d"]);p.prep_render.assert_not_called()


def test_no_unbounded_or_unconfirmed_execution():
    args=["--phase","gpu","--text","chair","--execute"]
    with pytest.raises(SystemExit): entry.main(args)
    assert not entry.matching({"phase":"cpu","status":"passed","sha_checked":True}, {})
    g=dict(status="passed",phase="cpu",release_verified=True,sha_checked=True,cache_fingerprint="x",workspace="a")
    assert entry.matching(g,{"workspace":"a"}) and not entry.matching(g,{"workspace":"b"})


def test_only_stops_the_owned_app():
    id="ap-"+"X"*22;argv=[]
    def cli(call,**kw):
        argv.append(call);return SimpleNamespace(stdout=json.dumps([{"App ID":id,"State":"stopped"}] if call[3:5]==["app","list"] else []))
    assert entry.confirm_release(id,"main",True,cli)
    assert "stop" in argv[0] and id in argv[0] and "--app-id" in argv[2]
    with pytest.raises(ValueError): entry.confirm_release("unrelated","main",True,cli)
    with pytest.raises(RuntimeError):
        entry.confirm_release(id,"main",False,lambda *a,**k:SimpleNamespace(stdout="[]"),lambda _:None)


def test_native_glb_readback(tmp_path):
    tris=pytest.importorskip("trimesh");np=pytest.importorskip("numpy")
    from PIL import Image
    p=tmp_path/"asset.glb";mesh=tris.creation.box()
    mesh.export(p);assert bc.check_glb(p,"geometry")["triangles"]==12
    with pytest.raises((ValueError,KeyError)): bc.check_glb(p,"pbr")
    uv=np.zeros((len(mesh.vertices),2)); rng=np.random.default_rng(123);uv[:]=rng.random(uv.shape)
    mesh.visual=tris.visual.texture.TextureVisuals(uv=uv,material=tris.visual.material.PBRMaterial(
        baseColorTexture=Image.new("RGBA",(16,16),"red"),metallicRoughnessTexture=Image.new("RGB",(16,16),"green")))
    mesh.export(p);r=bc.check_glb(p,"pbr");assert len(r["textures"])==2
    assert hashlib.sha256(p.read_bytes()).hexdigest()==r["sha256"]
    p.write_bytes(p.read_bytes()[:-1])
    with pytest.raises(ValueError): bc.check_glb(p,"geometry")
