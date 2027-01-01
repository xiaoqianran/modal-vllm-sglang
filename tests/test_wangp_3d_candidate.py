"""Offline gates for the candidate WanGP native 3D adapter."""
import io
import json
from pathlib import Path
import struct
import sys
from PIL import Image
import pytest

ROOT=Path(__file__).resolve().parents[1]
HERE=ROOT/"models"/"3d-001-wangp-pixal3d"
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(HERE))
from wangp_runner import check_image,inspect_glb,settings,source_configuration
from runtime.config.model_spec import validate
from runtime.config.model_cache import component_specs

def test_exact_recipe():
    recipe=settings("object.png")
    assert recipe["model_type"]=="pixal3d"
    assert recipe["spatial_upsampling"]=="direct3d_v3"
    assert recipe["spatial_postprocessing_parameters"]["direct3d_level"]==1024
    assert recipe["temporal_upsampling"]=="supratex"
    assert recipe["temporal_postprocessing_parameters"]["texture_size"]==4096
    c=source_configuration([Path("/data/weights")])
    assert c["transformer_quantization"]==c["text_encoder_quantization"]=="bf16"
    assert c["postprocessor_preload_mode"]=="dynamic"

def test_weight_lock_matches_pinned_cache():
    spec=validate(json.loads((HERE/"model.candidate.json").read_text()))
    lock=json.loads((HERE/"weight-lock.json").read_text())
    assert len(lock)==4
    for name,part in component_specs(spec).items():
        assert len(part["revision"])==40
        assert set(part["required_files"])==set(lock[name])
        assert all(item["size"]>0 for item in lock[name].values())
        assert all("int8" not in path and "nvfp4" not in path for path in part["required_files"])
    assert spec["research_only"]
    assert spec["kind"]=="mesh"
    with pytest.raises(ValueError): validate({**spec,"gpu":"L40S"})
    with pytest.raises(ValueError): validate({**spec,"research_only":False})

def png(mode="RGBA",size=32):
    b=io.BytesIO()
    Image.new(mode,(size,size)).save(b,"PNG")
    return b.getvalue()

def test_reference_validation():
    assert check_image(png())["size"]==[32,32]
    with pytest.raises(ValueError): check_image(png("RGB"))
    with pytest.raises(ValueError): check_image(b"")

def fixture_glb(path,texture_size):
    data=png("RGB",texture_size)
    doc={"asset":{"extras":{"wangp_object_camera":{"camera_angle_x":.7,"distance":2.0}}},
         "accessors":[{"count":3}],
         "meshes":[{"primitives":[{"indices":0}]}],
         "bufferViews":[{"byteLength":len(data),"byteOffset":0}],
         "materials":[{"pbrMetallicRoughness":{"baseColorTexture":{"index":0},"metallicRoughnessTexture":{"index":0}}}],
         "textures":[{"source":0}],"images":[{"bufferView":0}]}
    raw=json.dumps(doc).encode()
    raw+=b" "*(-len(raw)%4)
    data+=b"\0"*(-len(data)%4)
    path.write_bytes(struct.pack("<4sII",b"glTF",2,12+8+len(raw)+8+len(data))
                     +struct.pack("<I4s",len(raw),b"JSON")+raw
                     +struct.pack("<I4s",len(data),b"BIN\0")+data)

def test_glb_gate(tmp_path):
    p=tmp_path/"result.glb"
    fixture_glb(p,4096)
    assert inspect_glb(p)["texture_sizes"]==[[4096,4096],[4096,4096]]
    fixture_glb(p,2048)
    with pytest.raises(ValueError,match="4096"): inspect_glb(p)

def test_sprint_atlas_is_opt_in_incremental_and_posix():
    from wangp_preflight import image_commands
    from uv_atlas import ATLAS_SOURCE, ATLAS_FILES, install_command
    plain=image_commands()
    accelerated=image_commands("sprint3d")
    assert accelerated[:-1]==plain
    assert accelerated[-1]==install_command()
    assert "/opt/sprint3d-atlas" in accelerated[-1]
    assert ATLAS_SOURCE in accelerated[-1]
    assert all(sha in accelerated[-1] for sha in ATLAS_FILES.values())
    assert "pip install" not in accelerated[-1]


def test_vecshape_opt_in_exact_config_and_incremental_dependencies():
    from wangp_preflight import image_commands
    from vecshape_runner import VECSHAPE_SOURCE,VECSHAPE_DEFAULTS,VECSHAPE_GRID,install_commands
    plain=image_commands("sprint3d")
    accelerated=image_commands("sprint3d","vecshape")
    assert accelerated==plain+install_commands()
    assert VECSHAPE_SOURCE in accelerated[-2]
    assert "only-binary=:all:" in accelerated[-1]
    assert "--target /opt/vecshape-deps" in accelerated[-1]
    assert VECSHAPE_DEFAULTS=={"num_latents":4096,"steps":50,"guidance_scale":5.0,"training_timesteps":1000}
    assert VECSHAPE_GRID["resolution"]==512
    spec=validate(json.loads((HERE/"model.vecshape.candidate.json").read_text()))
    lock=json.loads((HERE/"weight-lock.vecshape.json").read_text())
    assert len(lock)==6
    assert sum(len(v) for v in lock.values())==55
    for name,part in component_specs(spec).items():
        assert len(part["revision"])==40
        assert set(part["required_files"])==set(lock[name])


def test_vecshape_does_not_require_fabricated_native_camera(tmp_path):
    p=tmp_path/"result.glb"
    fixture_glb(p,4096)
    raw=p.read_bytes()
    # Remove key while maintaining the GLB header/chunk sizes.
    p.write_bytes(raw.replace(b"wangp_object_camera", b"unrelated_camera___"))
    assert inspect_glb(p,require_native_camera=False)["faces"]==1
    with pytest.raises(ValueError,match="camera"):
        inspect_glb(p)


def test_batch_frozen_manifest_and_gate(tmp_path,monkeypatch):
    import hashlib
    import batch_acceptance as batch
    a=tmp_path/"a.png"; b=tmp_path/"b.png"
    a.write_bytes(png(size=32)); b.write_bytes(png(size=48))
    manifest=tmp_path/"inputs.json"
    entries=[{"id":"bookstore","path":a.name,"sha256":hashlib.sha256(a.read_bytes()).hexdigest()},
             {"id":"cafe","path":b.name,"sha256":hashlib.sha256(b.read_bytes()).hexdigest()}]
    manifest.write_text(json.dumps(entries))
    inputs=batch.read_manifest(manifest,"series")
    assert list(inputs)==["series-bookstore","series-cafe"]
    refs={name:ref for name,(_,ref) in inputs.items()}
    receipt={"inputs":refs,"shape_gate":{"input_checks":list(refs.values())}}
    def staged_only(*args):
        assert args[-1]=="staged"
        return "fingerprint"
    monkeypatch.setattr(batch,"validate_receipts",staged_only)
    assert batch.RESIDENCY=="staged"
    assert batch.batch_gate(receipt,{},inputs,"workspace","main",True)=="fingerprint"
    receipt["shape_gate"]["input_checks"].reverse()
    with pytest.raises(RuntimeError,match="preprocessing"): batch.batch_gate(receipt,{},inputs,"workspace","main",True)
    entries[1]["sha256"]="bad"
    manifest.write_text(json.dumps(entries))
    with pytest.raises(ValueError,match="SHA"): batch.read_manifest(manifest,"series")


def test_shared_receipt_gate_preserves_resident_requirements():
    from wangp_preflight import SOURCE,validate_receipts
    from vecshape_runner import VECSHAPE_SOURCE,VECSHAPE_DEFAULTS,VECSHAPE_GRID
    from uv_atlas import ATLAS_SOURCE,ATLAS_FILES
    ref=check_image(png())
    lock=json.loads((HERE/"weight-lock.vecshape.json").read_text())
    audit={"status":"passed","fingerprint":"fingerprint",
           "files":{f"{name}/{file}":{"bytes":item["size"],"sha256":item["sha256"] or "nonlfs-sha"}
                    for name,files in lock.items() for file,item in files.items()}}
    receipt={"status":"passed","source":SOURCE,"input":ref,"workspace":"workspace","environment":"main",
             "shape_backend":"vecshape","uv_backend":"sprint3d","fingerprint":"fingerprint",
             "supra_static_kv_enabled":False,
             "uv_gate":{"source":ATLAS_SOURCE,"sha256":ATLAS_FILES["sprint_uv.py"],"fixture":{"topology_exact":True}},
             "shape_gate":{"status":"passed","source":VECSHAPE_SOURCE,"sampling":VECSHAPE_DEFAULTS,
                           "grid":VECSHAPE_GRID,"gpu_tested":False}}
    def gate(residency):
        return validate_receipts(receipt,audit,ref,"workspace","main","sprint3d","vecshape",False,residency)
    assert gate("staged")=="fingerprint"
    with pytest.raises(RuntimeError,match="geometry level mismatch"):
        validate_receipts(receipt,audit,ref,"workspace","main","sprint3d","vecshape",False,"staged",1536)
    with pytest.raises(RuntimeError,match="residency policy"): gate("resident")
    receipt["residency"]="resident"
    with pytest.raises(RuntimeError,match="residency policy"): gate("staged")
    with pytest.raises(RuntimeError,match="weight header"): gate("resident")
    receipt["weight_plan"]={"selected_payload_bytes":1}
    with pytest.raises(RuntimeError,match="residency/PLY"): gate("resident")
    receipt["shape_gate"].update(binary_handoff={"triangle_corners_exact":True},
                                 logical_weight_bytes={"dit":1,"decoder":1,"image_encoder":1})
    assert gate("resident")=="fingerprint"


def test_native_preview_contract_for_resident_and_staged(tmp_path):
    from wangp_runner import copy_native_preview
    for filename in ("result.glb","native-gallery-output.glb"):
        glb=tmp_path/filename
        with pytest.raises(RuntimeError,match="Missing native PNG"):
            copy_native_preview(glb,tmp_path/"preview.png")
        glb.with_suffix(".png").write_bytes(png(size=32))
        with pytest.raises(RuntimeError,match="Invalid native preview"):
            copy_native_preview(glb,tmp_path/"preview.png")
        raw=png(size=512)
        glb.with_suffix(".png").write_bytes(raw)
        copy_native_preview(glb,tmp_path/"preview.png")
        assert (tmp_path/"preview.png").read_bytes()==raw
