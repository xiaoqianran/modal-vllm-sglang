"""Offline profile selection, cache identity and fair comparison contracts."""
import hashlib
import importlib
from unittest.mock import Mock, patch

import pytest

from runtime.config.catalog import catalog
from runtime.config.model_cache import cache_directory, component_specs
from runtime.config.model_spec import ROOT, parameters, validate
from runtime.engines.profiles import engine_name
from runtime.utils.files import read_json
from tools.download_models import plan, run
from tools.compare_image_profiles import (paired_specs, reference_png, validate_comparison,
                                          cases, inspect_image, measure, main)


@pytest.mark.parametrize("selector,alternate,steps", [("024", "032", 40), ("025", "033", 16)])
def test_native_profiles_reuse_ready_cache_and_support_both_operations(selector, alternate, steps):
    old, omni = paired_specs(selector)
    assert catalog(selector, profile="vllm") == catalog(alternate)
    assert catalog(alternate, profile="sglang") == catalog(selector)
    assert engine_name(old) == "sglang" and engine_name(omni) == "vllm"
    assert old["app_name"] != omni["app_name"]
    assert cache_directory(old) == cache_directory(omni)
    assert component_specs(old) == component_specs(omni)
    assert plan(old)["sources"] == plan(omni)["sources"]
    assert plan(omni)["cache_root"] == plan(old)["cache_root"]
    assert omni["uv_requirements"] == "vllm-omni-0.34.0-cu130.txt"
    assert omni["command"][omni["command"].index("--dtype")+1] == "bfloat16"
    assert omni["env"]["LD_PRELOAD"] == "/opt/vllm-omni-cudnn/nvidia/cudnn/lib/libcudnn.so.9"
    assert "nvidia-cudnn-cu13==9.25.1.1" in omni["build_commands"][1]
    assert "--require-hashes" in omni["build_commands"][1]
    assert "torch.backends.cudnn.version() == 92501" in omni["build_commands"][2]
    app = importlib.import_module("models." + catalog(alternate)["directory"] + ".app")
    assert app.app.name == omni["app_name"]
    for op in ("t2i", "i2i"):
        payload = parameters(omni, {}, op)
        assert payload["num_inference_steps"] == steps
        assert payload["output_format"] == "png" and payload["response_format"] == "b64_json"
        assert "negative_prompt" not in payload and "guidance_scale" not in payload
        assert payload.get("true_cfg_scale") == (1.0 if steps == 40 else None)
    with (patch("tools.download_models.run_cache_maintenance", return_value={"ready": True, "fingerprint": "same"}),
          patch("modal_benchmark.hf.create_downloader") as downloader):
        assert run(omni)["download"]["status"] == "REUSED"
        downloader.assert_not_called()


def test_resident_is_explicit_and_only_changes_residency_not_default():
    auto, _ = paired_specs("025")
    resident, _ = paired_specs("025", "sglang-resident")
    assert catalog("025")["directory"] == "image-006-flux-3-image-klein"
    assert catalog("025", profile="sglang") == catalog("025")
    assert catalog("025", profile="sglang-resident") == catalog("034")
    assert catalog("025", profile="vllm") == catalog("033")
    assert resident["deployment_profile"] == "sglang-resident"
    keys = {"service", "service_directory", "app_name", "deployment_profile"}
    assert resident["command"] == [*auto["command"], "--component-residency", "all=resident"]
    assert {k: v for k, v in resident.items() if k not in keys | {"command"}} == {
        k: v for k, v in auto.items() if k not in keys | {"command"}}
    with pytest.raises(ValueError):
        validate({**resident, "deployment_profile": "vllm-resident"})


@pytest.mark.parametrize("selector", ["024", "025"])
def test_benchmark_uses_identical_reference_seed_and_sampling_without_cloud(selector):
    specs = paired_specs(selector)
    blob = reference_png(selector)
    sha = hashlib.sha256(blob).hexdigest()
    assert blob == reference_png(selector)
    info = inspect_image(blob)
    assert info["size"] == [1024, 1024]
    if selector == "024":
        assert info["alpha_extrema"] == [0, 255]
        assert info["near_transparent_fraction"] > 0.4
    else:
        assert info["mode"] == "RGB" and "alpha_extrema" not in info
    ref = {"path": "workflow-inputs/" + sha, "sha256": sha, "size": len(blob)}
    comparison = validate_comparison(selector, specs, ref)
    for spec in specs:
        inputs = cases(selector, spec, ref)
        assert inputs[0]["seed"] == 42 and inputs[1]["seed"] == 43
        assert inputs[1]["image_artifact"] == ref
        assert inputs[2]["seed"] == (44 if selector == "024" else 42)
    assert comparison["budget_seconds_per_app"] == 600
    assert comparison["calls_per_app"] == (3 if selector == "024" else 5)
    with patch("modal.Volume.from_name") as volume:
        main([selector, "--engine", "vllm"])
        volume.assert_not_called()


def test_timeout_cancels_only_the_ephemeral_call():
    from time import perf_counter
    call = Mock()
    call.return_value.get.side_effect = TimeoutError
    with pytest.raises(TimeoutError):
        measure(call, perf_counter() + 5)
    call.return_value.cancel.assert_called_once_with(terminate_containers=True)
    never = Mock()
    with pytest.raises(TimeoutError):
        measure(never, perf_counter() - 1)
    never.assert_not_called()
