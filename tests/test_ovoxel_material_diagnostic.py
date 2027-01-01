import hashlib
import io
import json
import struct
from pathlib import Path
from types import ModuleType,SimpleNamespace

import pytest
np=pytest.importorskip('numpy')
from PIL import Image

from runtime.serving.ovoxel_material_diagnostic import Capture, cpu_replay, replay_files, sample_indices


class NumpyBridge:
    take_rows=staticmethod(lambda x,i:x[i])
    take_queries=staticmethod(lambda x,i:x[:,i])
    array=staticmethod(lambda x:x.copy())
    nbytes=staticmethod(lambda x:x.nbytes)
    unit_like=staticmethod(np.ones_like)


def write_glb(path,rgba,mr,webp=False):
    blob=b"";views=[];images=[]
    mime="image/webp" if webp else "image/png"
    for image in (rgba,mr):
        buf=io.BytesIO()
        Image.fromarray(image).save(buf,"WEBP" if webp else "PNG",lossless=True)
        data=buf.getvalue()
        views.append(dict(buffer=0,byteOffset=len(blob),byteLength=len(data)))
        images.append(dict(bufferView=len(views)-1,mimeType=mime))
        blob+=data+b"\0"*((-len(data))%4)
    tex=[{"extensions":{"EXT_texture_webp":{"source":i}}} if webp else {"source":i} for i in range(2)]
    doc=json.dumps(dict(asset={"version":"2.0"},materials=[{"pbrMetallicRoughness":{"baseColorTexture":{"index":0},"metallicRoughnessTexture":{"index":1}}}],textures=tex,images=images,bufferViews=views,buffers=[{"byteLength":len(blob)}])).encode()
    doc+=b" "*((-len(doc))%4)
    path.write_bytes(struct.pack("<4sII",b"glTF",2,28+len(doc)+len(blob))+struct.pack("<I4s",len(doc),b"JSON")+doc+struct.pack("<I4s",len(blob),b"BIN\0")+blob)


def fixture():
    attrs=np.array([[.2,.4,.6,.3,.8,1],[.8,.1,.1,.9,.2,.5]],dtype=np.float32)
    coords=np.array([[0,0,0,0],[0,1,0,0]],dtype=np.int32)
    shape=(1,6,4,4,4)
    queries=np.array([[[.5,.5,.5],[1.,.5,.5],[1.75,.5,.5],[3.,3.,3.]]],dtype=np.float32)
    # Independent expected sparse sample for chosen known sites, including a partially
    # supported query that renormalizes and a completely missing query.
    return attrs,coords,shape,queries,np.array([attrs[0],(attrs[0]+attrs[1])*.5,attrs[1],np.zeros(6)],dtype=np.float32)


def fake_exporter(module,path,attrs,coords,shape,queries,webp=False):
    mask=np.array([[True,False,True],[True,True,False]])
    values=np.zeros((2,3,6),dtype=np.float32)
    values[mask]=module.grid_sample_3d(attrs,coords,shape,queries,mode="trilinear")[0]
    bad=(~mask).astype(np.uint8)
    rgb=module.cv2.inpaint((values[:,:,:3]*255).astype(np.uint8),bad,3,1)
    metal=module.cv2.inpaint((values[:,:,3:4]*255).astype(np.uint8),bad,1,1)
    rough=module.cv2.inpaint((values[:,:,4:5]*255).astype(np.uint8),bad,1,1)
    alpha=module.cv2.inpaint((values[:,:,5:6]*255).astype(np.uint8),bad,1,1)
    rgba=np.concatenate([rgb,alpha.reshape(2,3,1)],axis=2)
    mr=np.stack([np.zeros((2,3),np.uint8),rough.reshape(2,3),metal.reshape(2,3)],axis=2)
    write_glb(path,rgba,mr,webp)


def fake_module(corrupt=False):
    m=ModuleType("fake_ovoxel");m.__file__=__file__
    calls=[]
    def sample(attrs,coords,shape,grid,mode):
        calls.append(len(grid[0]))
        # Use mathematical CPU implementation under test for the full route; fixed expected
        # values and hit-mask are independently asserted below.
        x,y=cpu_replay(attrs,coords,shape,grid[0])
        return x.astype(np.float32)[None]
    def inpaint(image,bad,*a):
        out=image.copy();out[bad.astype(bool)]=7
        if corrupt:out[~bad.astype(bool)]=0
        return out[:,:,0] if out.ndim==3 and out.shape[2]==1 else out
    m.grid_sample_3d=sample;m.cv2=SimpleNamespace(inpaint=inpaint)
    return m,calls


@pytest.mark.parametrize("webp",[False,True])
def test_end_to_end_capture_and_replay(tmp_path,webp):
    attrs,coords,shape,queries,expected=fixture()
    m,calls=fake_module();old_sample=m.grid_sample_3d;old_cv2=m.cv2
    baseline=tmp_path/"baseline.glb";fake_exporter(m,baseline,attrs,coords,shape,queries,webp)
    captured=tmp_path/"captured.glb"
    cap=Capture(tmp_path,"pbr",bridge=NumpyBridge(),maximum=4)
    with cap.instrument(m):fake_exporter(m,captured,attrs,coords,shape,queries,webp)
    assert m.grid_sample_3d is old_sample and m.cv2 is old_cv2
    assert calls==[4,4,4] # baseline, original capture sample, separate support probe
    # Lossless fixture has one completely missing point, yet partial support is normalized.
    np.testing.assert_allclose(cap.sampled,expected,rtol=0,atol=1e-6)
    np.testing.assert_allclose(cap.support,[1,1,1,0])
    assert baseline.read_bytes()==captured.read_bytes()
    r=cap.finish(captured)
    assert r["support_miss_fraction"]==.25 and r["inpaint_observed_exact"] is True
    assert r["glb_channel_max_error"]==[0]*6 and r["raw_full_capture"]
    assert len(r["artifacts"])==2
    result=replay_files(tmp_path/"pbr-raw-voxels.npz",tmp_path/"pbr-sampled-material.npz")
    assert result["cpu_vs_runtime_hit_mask_equal"] and max(result["cpu_vs_runtime_channel_max_abs"])<1e-7


def test_sample_bound_and_no_raw(tmp_path):
    attrs,coords,shape,queries,_=fixture()
    m,calls=fake_module();cap=Capture(tmp_path,"small",bridge=NumpyBridge(),maximum=2,cap=0)
    with cap.instrument(m):fake_exporter(m,tmp_path/"x.glb",attrs,coords,shape,queries)
    r=cap.finish(tmp_path/"x.glb")
    assert calls==[4,2] and len(cap.sample_ids)==2 and not r["raw_full_capture"]
    assert list(r["artifacts"])==["small-sampled-material.npz"]
    assert sample_indices(400000).size==65536


def test_fail_closed_changed_inpainting_and_restore(tmp_path):
    attrs,coords,shape,queries,_=fixture();m,calls=fake_module(corrupt=True)
    old=m.cv2;sample=m.grid_sample_3d
    cap=Capture(tmp_path,"bad",bridge=NumpyBridge(),cap=0)
    with pytest.raises(RuntimeError,match="changed a covered"):
        with cap.instrument(m):fake_exporter(m,tmp_path/"x.glb",attrs,coords,shape,queries)
    assert m.cv2 is old and m.grid_sample_3d is sample and not (tmp_path/"x.glb").exists()


def test_fail_closed_wrong_shape_and_duplicates():
    attrs,coords,shape,queries,expected=fixture()
    with pytest.raises(ValueError,match="Duplicate"):
        cpu_replay(attrs,np.repeat(coords[:1],2,axis=0),shape,queries[0])
    with pytest.raises(ValueError,match="outside shape"):
        cpu_replay(attrs,coords+5,shape,queries[0])
    with pytest.raises(ValueError,match="Non-finite"):
        cpu_replay(attrs,coords,shape,queries[0]*float("nan"))


def test_actual_opencv_telea_preserves_covered_samples(tmp_path):
    cv2=pytest.importorskip("cv2")
    attrs,coords,shape,queries,_=fixture()
    m,_=fake_module();m.cv2=cv2
    cap=Capture(tmp_path,"realcv2",bridge=NumpyBridge(),cap=0)
    with cap.instrument(m):fake_exporter(m,tmp_path/"real.glb",attrs,coords,shape,queries)
    result=cap.finish(tmp_path/"real.glb")
    assert result["glb_channel_max_error"]==[0]*6


def test_texture_state_and_latent_archive(tmp_path):
    from runtime.serving.ovoxel_material_diagnostic import trellis_texture_state,array_archive
    attrs,coords,_,_,_=fixture()
    shape=SimpleNamespace(coords=coords,feats=attrs)
    condition=np.ones((1,4,5),np.float32);calls=[]
    def sample(cond,flow,prev,params):
        calls.append((cond,flow,prev,params))
        return SimpleNamespace(coords=prev.coords,feats=prev.feats*2)
    pipe=SimpleNamespace(sample_tex_slat=sample,tex_slat_sampler_params={"steps":12})
    def rng():return {"cpu_rng":np.array([5,7],np.uint8),"cuda_rng":np.array([8,9],np.uint8)}
    path=tmp_path/"tex-state.npz";cond={"cond":condition,"neg_cond":condition*0}
    with trellis_texture_state(pipe,path,bridge=NumpyBridge(),rng=rng) as state:
        out=pipe.sample_tex_slat(cond,"same flow",shape,{"guidance":3})
    assert pipe.sample_tex_slat is sample and len(calls)==1
    assert state["sampler_params"]=={"steps":12,"guidance":3}
    with np.load(path) as data:
        np.testing.assert_array_equal(data["cond"],condition)
        np.testing.assert_array_equal(data["cpu_rng"],[5,7])
        np.testing.assert_array_equal(data["shape_feats"],shape.feats)
        np.testing.assert_array_equal(data["tex_feats"],out.feats)
    path=tmp_path/"latent.npz"
    r=array_archive(path,{"coords":coords,"shape_raw":attrs,"tex_raw":attrs},bridge=NumpyBridge())
    assert r["bytes"]==path.stat().st_size
    with pytest.raises(ValueError,match="exceeds"):
        array_archive(tmp_path/"other.npz",{"coords":coords,"shape_raw":attrs},bridge=NumpyBridge(),cap=2)
    with pytest.raises(RuntimeError,match="Missing"):
        with trellis_texture_state(pipe,tmp_path/"missing.npz",bridge=NumpyBridge(),rng=rng):pass
    assert pipe.sample_tex_slat is sample


def test_area_weighted_surface_audit_reads_actual_glb(tmp_path):
    trimesh=pytest.importorskip("trimesh")
    from tools.ovoxel_surface_audit import read
    mesh=trimesh.creation.box()
    mesh.visual=trimesh.visual.texture.TextureVisuals(uv=np.full((len(mesh.vertices),2),.5),
        material=trimesh.visual.material.PBRMaterial(baseColorTexture=Image.new("RGBA",(4,4),(10,20,30,255)),
            metallicRoughnessTexture=Image.new("RGB",(4,4),(0,200,10)),baseColorFactor=np.array([255]*4,dtype=np.uint8),
            roughnessFactor=1.,metallicFactor=1.))
    path=tmp_path/"box.glb";mesh.export(path)
    r=read(path,100)
    p=r["primitives"][0]
    assert r["samples_per_primitive"]==100 and p["faces"]==12
    assert p["dark_pct"]==100 and p["dark_and_alpha95_pct"]==100 and p["all6_zero_pct"]==0
    assert p["luma_quantiles"][3]==pytest.approx(np.dot([10,20,30],[.2126,.7152,.0722])/255)
