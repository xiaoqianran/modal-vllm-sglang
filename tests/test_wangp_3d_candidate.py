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
    from acceptance import image_commands
    from uv_atlas import ATLAS_SOURCE, ATLAS_FILES, install_command
    plain=image_commands()
    accelerated=image_commands("sprint3d")
    assert accelerated[:-1]==plain
    assert accelerated[-1]==install_command()
    assert "/opt/sprint3d-atlas" in accelerated[-1]
    assert ATLAS_SOURCE in accelerated[-1]
    assert all(sha in accelerated[-1] for sha in ATLAS_FILES.values())
    assert "pip install" not in accelerated[-1]
