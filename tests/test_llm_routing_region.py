"""Standalone HTTP route selection; no GPU or cloud calls."""
from pathlib import Path
from unittest.mock import patch

import modal
import pytest

from runtime.config.catalog import catalog
from runtime.config.model_spec import validate
from runtime.serving.llm_runtime import create_llm_app
from runtime.utils.files import read_json

ROOT = Path(__file__).resolve().parents[1]
LLM = ROOT / "models/language-003-qwen4-35b-basalt/model.json"
MEDIA = ROOT / "models/image-001-moss-image/model.json"


def variant(region):
    spec = read_json(LLM)
    spec["routing_region"] = region
    if region != "us-east":
        for field in ("app_name", "endpoint_label"):
            spec[field] += "-" + region
    return spec


@pytest.mark.parametrize("region", ["us-east", "us-west", "eu-west", "ap-south"])
def test_supported_function_route(region, tmp_path):
    import json
    spec = validate(variant(region))
    path = tmp_path / "model.json"
    path.write_text(json.dumps(spec), encoding="utf-8")
    original_cls = modal.App.cls
    with patch("runtime.serving.llm_runtime.build_image", return_value=modal.Image.debian_slim()), \
            patch("runtime.serving.llm_runtime.model_mounts", return_value={}), \
            patch.object(modal.App, "cls", autospec=True, side_effect=original_cls) as register:
        app, _ = create_llm_app(path)
        assert app.name == spec["app_name"]
        assert register.call_args.kwargs["routing_region"] == region
        assert "region" not in register.call_args.kwargs


def test_default_registration_does_not_change():
    spec = read_json(LLM)
    original_cls = modal.App.cls
    with patch("runtime.serving.llm_runtime.build_image", return_value=modal.Image.debian_slim()), \
            patch("runtime.serving.llm_runtime.model_mounts", return_value={}), \
            patch.object(modal.App, "cls", autospec=True, side_effect=original_cls) as register:
        app, _ = create_llm_app(LLM)
        assert app.name == spec["app_name"]
        assert "routing_region" not in register.call_args.kwargs
        assert "region" not in register.call_args.kwargs


@pytest.mark.parametrize("region", ["ap", "ap-southeast", "ap-southeast-2", "ca-central", None, 5, []])
def test_invalid_function_route(region):
    spec = read_json(LLM)
    spec["routing_region"] = region
    with pytest.raises(ValueError, match="Invalid Function routing_region"):
        validate(spec)


@pytest.mark.parametrize("key", ["app_name", "endpoint_label"])
def test_nondefault_route_requires_new_identity(key):
    spec = variant("ap-south")
    spec[key] = read_json(LLM)[key]
    with pytest.raises(ValueError, match=f"new {key}"):
        validate(spec)


def test_no_implicit_routing_change_for_spawn_based_media():
    spec = read_json(MEDIA)
    spec["routing_region"] = "ap-south"
    with pytest.raises(ValueError, match="standalone HTTP LLM"):
        validate(spec)


def test_archived_external_llm_cannot_set_route():
    spec = read_json(ROOT / "models/language-001-qwen38-pi/model.json")
    spec["routing_region"] = "ap-south"
    with pytest.raises(ValueError, match="active standalone HTTP LLM"):
        validate(spec)


def test_catalog_inspect_exposes_optional_route(tmp_path):
    import json
    path = tmp_path / "models/language-003-qwen4-35b-basalt/model.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(variant("ap-south")), encoding="utf-8")
    assert catalog("language-003", root=tmp_path)["routing_region"] == "ap-south"
