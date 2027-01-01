from pathlib import Path
import json
import sys

ROOT=Path(__file__).resolve().parents[1]
MOD=ROOT/"models"/"3d-002-trellis2-sage"
sys.path.insert(0,str(MOD))
from sage_runner import SETTINGS, STAGES, config, image_info
from runtime.config.model_spec import validate
from runtime.config.model_cache import component_specs
from PIL import Image
import io
import pytest

def test_spec_all_original_weights_locked():
    spec=validate(json.loads((MOD/"model.candidate.json").read_text()))
    lock=json.loads((MOD/"weight-lock.json").read_text())
    assert len(lock)==9
    for e in lock:
        assert e["name"] in component_specs(spec)[e["root"]]["required_files"]
        assert len(e["sha256"])==64 and e["size"]>0

def test_native_sage_quality_settings():
    assert SETTINGS["pipeline"]=="1536_cascade"
    assert SETTINGS["resolution"]==1536
    assert SETTINGS["texture_size"]==4096
    assert SETTINGS["steps"]==12
    assert SETTINGS["max_num_tokens"]==98304
    assert SETTINGS["faces"]==2000000
    assert SETTINGS["profiles"]==["native","sage"]
    assert SETTINGS["low_vram"] is False

def test_local_config_and_native_sampling(tmp_path):
    paths={n:tmp_path/n for n in ("model","decoder","dino")}
    for p in paths.values(): p.mkdir()
    args={"models":{"model":"ckpts/model","decoder":"microsoft/TRELLIS-image-large/ckpts/decoder"},
        "image_cond_model":{"args":{"model_name":"facebook/dinov3-vitl16-pretrain-lvd1689m"}},
        "rembg_model":{"args":{"model_name":"briaai/RMBG-2.0"}}}
    for stage in STAGES: args[stage+"_sampler"]={"name":"FlowEulerGuidanceIntervalSampler","params":{"steps":12}}
    for key in ("model","decoder"):
        p=paths[key]/"ckpts";p.mkdir()
        for ext in (".json",".safetensors"): (p/(key+ext)).touch()
    (paths["model"]/"pipeline.json").write_text(json.dumps({"args":args}))
    rewritten=config(paths)["args"]
    assert rewritten["image_cond_model"]["args"]["model_name"]==str(paths["dino"])
    assert rewritten["low_vram"] is False
    assert rewritten["models"]["decoder"]==str(paths["decoder"]/"ckpts"/"decoder")
    (paths["decoder"]/"ckpts"/"decoder.safetensors").unlink()
    with pytest.raises(RuntimeError,match="Missing local checkpoint"):config(paths)

def test_rgba_required():
    b=io.BytesIO(); Image.new("RGB",(2,2)).save(b,format="PNG")
    with pytest.raises(ValueError,match="RGBA"):image_info(b.getvalue())
    b=io.BytesIO(); Image.new("RGBA",(2,2),(1,2,3,4)).save(b,format="PNG")
    with pytest.raises(ValueError,match="solid"):image_info(b.getvalue())
    b=io.BytesIO(); im=Image.new("RGBA",(4,4),(0,0,0,0));im.paste((1,2,3,255),(0,0,3,3));im.save(b,format="PNG")
    assert image_info(b.getvalue())["size"]==[4,4]
