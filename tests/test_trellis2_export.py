"""CPU-only contracts for the optional same-surface UV benchmark."""
import sys
from pathlib import Path
import pytest

HERE = Path(__file__).resolve().parents[1] / "models/3d-002-trellis2-sage"
sys.path.insert(0, str(HERE))
from export_pair import Timer

def test_failure_stage_survives():
    receipt, times = {}, {}
    timer = Timer(receipt,lambda:None)
    with timer.stage(times,"good"): pass
    assert times["good"] >= 0 and not receipt
    with pytest.raises(RuntimeError), timer.stage(times,"bad"):
        raise RuntimeError()
    assert receipt["active_export_stage"] == "bad" and "bad" not in times

@pytest.fixture
def fx():
    np = pytest.importorskip("numpy")
    from export_quality import surface_probe, material_delta
    f=np.array([[0,1,2],[2,1,3]],dtype=int)
    uv=np.array([[.05,.05],[.95,.05],[.05,.95],[.95,.95]])
    tex=np.arange(64,dtype=np.uint8).reshape(8,8,1)
    maps=[np.repeat(tex,4,axis=2),np.repeat(tex,3,axis=2)]
    def probe(mapped, idx, vertices=uv, color=maps):
        return surface_probe(f,mapped,idx,vertices,color,4)
    return np,f,uv,maps,probe,material_delta

def test_reordered_cyclic_triangles_and_split_uv_seams(fx):
    np,f,uv,maps,p,delta=fx
    base,a=p(f,f)
    reordered=np.roll(f[::-1],1,axis=1)
    # Six UV vertices instead of four; winding and surface pixels are identical.
    info,b=p(reordered,np.arange(6).reshape(2,3),uv[reordered].reshape(6,2))
    d=delta(a,b)
    assert info["matched_fraction"]==1 and d["matched_triangles"]==2
    assert d["base_rgba"]["mae_by_channel_0_255"]==[0.0]*4
    assert d["packed_roughness_metallic"]["p95_by_channel_0_255"]==[0.0]*2

def test_flipped_winding_is_not_the_same_surface(fx):
    np,f,uv,maps,p,_=fx
    with pytest.raises(ValueError,match="outside canonical"):
        p(f[:,::-1],f[:,::-1])

def test_changed_roughness_is_not_hidden_by_empty_red_channel(fx):
    np,f,uv,maps,p,delta=fx
    _,a=p(f,f)
    mr=maps[1].copy(); mr[...,1]+=50
    _,b=p(f,f,color=[maps[0],mr])
    d=delta(a,b)["packed_roughness_metallic"]
    assert d["mae_by_channel_0_255"]==pytest.approx([50,0])
    assert d["p95_by_channel_0_255"]==pytest.approx([50,0])

def test_missing_face_is_reported(fx):
    _,f,_,_,p,_=fx
    r,_=p(f[:1],f[:1]); assert r["matched_fraction"]==.5 and r["missing_faces"]==1


@pytest.mark.parametrize("case", ["dense", "islands", "border"])
def test_parallel_fill_matches_four_serial_telea_calls(case):
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    from export_pair import fill_material_maps

    rng = np.random.default_rng(42)
    color = rng.integers(0, 256, (97, 143, 3), dtype=np.uint8)
    alpha, rough, metal = rng.integers(0, 256, (3, 97, 143), dtype=np.uint8)
    mask = np.zeros_like(alpha)
    if case == "islands":
        mask[1::3, 2::4] = 1
        mask[20:70, 55:66] = 1
    elif case == "border":
        mask[:20, :] = mask[:, -9:] = 1
    original = mask.copy()
    rgba, mr = fill_material_maps(color, alpha, rough, metal, mask)
    np.testing.assert_array_equal(mask, original)
    for actual, data, radius in (
        (rgba[..., :3], color, 3), (rgba[..., 3], alpha, 1),
        (mr[..., 1], rough, 1), (mr[..., 2], metal, 1),
    ):
        np.testing.assert_array_equal(actual, cv2.inpaint(data, mask, radius, cv2.INPAINT_TELEA))
    assert not mr[..., 0].any()
