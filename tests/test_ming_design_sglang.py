"""Offline contracts for the Design 0.2 native SGLang candidate."""
from pathlib import Path
import json
import pytest

from runtime.config.model_cache import cache_directory, component_specs
from runtime.config.model_spec import validate
from runtime.config.catalog import catalog
from runtime.engines.ming_design_launcher import model_view, REVISION, NAME

ROOT = Path(__file__).resolve().parents[1]


def test_candidate_exact_model_weight_cache_and_quality():
    legacy = validate(json.loads((ROOT / "models/image-003-ming-image-design/model.json").read_text()))
    layer = validate(json.loads((ROOT / "models/image-003-ming-image-design-layer-sglang/model.candidate.json").read_text()))
    spec = validate(json.loads((ROOT / "models/image-003-ming-image-design-sglang/model.json").read_text()))
    assert spec["model"] == legacy["model"]
    assert spec["revision"] == legacy["revision"] == REVISION
    assert cache_directory(spec) == cache_directory(legacy)
    assert component_specs(spec) == component_specs(legacy)
    for key in ("uv_requirements", "uv_packages", "build_commands", "uv_torch_backend"):
        assert spec[key] == layer[key]
    assert spec["defaults"]["num_inference_steps"] == 12
    assert spec["defaults"]["size"] == "2048x2048"
    assert spec["defaults"]["guidance_scale"] == 1
    assert spec["gpu"] == "RTX-PRO-6000"
    assert spec["memory_snapshot"] == "off"
    assert catalog("image-003")["directory"] == "image-003-ming-image-design"
    assert catalog("image-003", profile="sglang")["directory"] == "image-003-ming-image-design-sglang"
    assert catalog("image-003", profile="vllm")["directory"] == "image-003-ming-image-design"


def test_reject_wrong_checkpoint(tmp_path):
    bad = tmp_path / "Ming-Image-0.1-Design" / REVISION / "model"
    bad.mkdir(parents=True)
    with pytest.raises(ValueError):
        model_view(bad, tmp_path)
    bad = tmp_path / NAME / "wrong" / "model"
    bad.mkdir(parents=True)
    with pytest.raises(ValueError):
        model_view(bad, tmp_path)
