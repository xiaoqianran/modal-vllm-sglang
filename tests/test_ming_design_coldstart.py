"""Offline checks for the explicit Ming Design fast-start candidate."""
import io
import json
import pytest
from PIL import Image, ImageDraw

from runtime.config.model_cache import component_specs
from runtime.config.model_spec import validate
from tools.ming_design_coldstart import candidate, inputs, quality, MANIFEST, KV_BYTES, CANDIDATE_YAML
from runtime.tasks.task_spec import prepare


def test_candidate_keeps_production_and_quality_contract():
    base = validate(json.loads(MANIFEST.read_text(encoding="utf8")))
    spec = candidate()
    for key in ("gpu","model","revision","defaults","options","operation","operations",
                "enable_image_edits","uv_requirements","uv_packages","memory_snapshot"):
        assert spec[key] == base[key]
    assert component_specs(spec)==component_specs(base)
    assert spec["build_commands"][:-1] == base["build_commands"]
    assert base["build_commands"][-1] != spec["build_commands"][-1]
    assert CANDIDATE_YAML in spec["command"]
    assert CANDIDATE_YAML not in base["command"]
    assert spec["deployment_profile"] == "vllm-coldstart"
    assert spec["app_name"] != base["app_name"]
    assert spec["endpoint_label"] != base["endpoint_label"]
    command=spec["build_commands"][-1]
    assert "'skip_mm_profiling']=True" in command
    assert f"'kv_cache_memory_bytes']={KV_BYTES}" in command
    assert "'diffusion_flashinfer_autotune']=False" in command
    for case in inputs():
        payload,_=prepare(spec,case)
        assert payload["size"]=="2048x2048" and payload["num_inference_steps"]==12
        assert payload["guidance_scale"]==1.0 and payload["seed"]==42


def make_image(color):
    im=Image.new("RGBA",(2048,2048),"ivory")
    ImageDraw.Draw(im).rectangle((120,120,350,350),fill=color)
    buf=io.BytesIO()
    im.save(buf,format="PNG")
    return buf.getvalue()


def test_quality_distinguishes_pixel_and_byte_identity():
    source=make_image("red")
    same=quality(source,source)
    different=quality(make_image("blue"),source)
    assert same["exact_pixels"] and same["exact_bytes"]
    assert same["channel_mean_absolute_error"]==[0.0]*4
    assert not different["exact_pixels"] and not different["exact_bytes"]
    assert different["channel_mean_absolute_error"][0]>0.0
    assert "local_ssim_rgb" in same or "global_ssim_rgb" in same


def test_quality_rejects_wrong_canvas():
    buf=io.BytesIO(); Image.new("RGB",(16,16),"black").save(buf,format="PNG")
    with pytest.raises(RuntimeError):
        quality(buf.getvalue(),make_image("red"))

