"""CPU-only contract tests for Ming Design's SM120 wheel and cache recipe."""
import json
from pathlib import Path
from unittest.mock import patch
import pytest

from runtime.config.model_spec import validate
from runtime.engines.sglang import kernel_cache_namespace
from runtime.engines.vllm import kernel_cache_env
from runtime.serving.image_builder import build_image

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "models/image-003-ming-image-design/model.json"


def spec():
    return validate(json.loads(CONFIG.read_text(encoding="utf-8")))


def identity():
    return dict(deployment_version="locked-release", spec_hash="config",
                gpu_name="NVIDIA RTX PRO 6000 Blackwell Server Edition",
                driver_version="620.70", cpu_model="EPYC", cpu_flags_hash="flags")


def test_pro6000_self_built_pinned_wheel_recipe():
    s = spec()
    assert s["gpu"] == "RTX-PRO-6000"
    assert s["image"] == "debian_slim"
    assert s["memory_snapshot"] == "off"
    assert s["defaults"]["size"] == "2048x2048"
    assert s["defaults"]["num_inference_steps"] == 12
    lock = (ROOT / "runtime/serving/locks" / s["uv_requirements"]).read_text()
    for pkg in ("flashinfer-cubin", "flashinfer-jit-cache-sm120f"):
        req = next(p for p in s["uv_packages"] if p.startswith(pkg + " @ "))
        assert pkg in s["uv_only_binary"]
        assert req in lock and req + " " + chr(92) + "\n    --hash=sha256:" in lock
    assert not any(p.startswith("flashinfer-jit-cache @ ") for p in s["uv_packages"])
    assert not any(p.startswith("flashinfer-jit-cache @ ") for p in lock.splitlines())
    assert "--no-deps --require-hashes --only-binary=:all:" in s["build_commands"][1]
    assert "567dc9a3fa1bc0f9856fbd7e2550ce3e4b169a69ca2accb6c6e0a45648c61c6c" in s["build_commands"][1]
    assert "compute_120a,code=sm_120a" in s["build_commands"][0]
    assert "compute_100a" not in s["build_commands"][0]
    assert not any("install-cubin-wheel" in cmd for cmd in s["build_commands"])
    with patch("runtime.serving.modal_setup.runtime_image") as builder:
        build_image(s, offline=True)
        assert builder.call_args.kwargs["uv_requirements"] == s["uv_requirements"]


def test_incremental_cache_identity_is_fail_closed_and_isolated():
    s = spec()
    i = identity()
    namespace = kernel_cache_namespace(i)
    paths = kernel_cache_env(s, namespace)
    assert set(paths) == {"VLLM_CACHE_ROOT", "TRITON_CACHE_DIR",
                          "TORCHINDUCTOR_CACHE_DIR", "CUDA_CACHE_PATH",
                          "FLASHINFER_WORKSPACE_BASE"}
    assert len(set(paths.values())) == 5
    assert all("/data/models/ming-design/engine-cache/" + namespace in p
               for p in paths.values())
    assert kernel_cache_env(s, kernel_cache_namespace(i)) == paths
    for key in i:
        changed = dict(i, **{key: "changed"})
        assert kernel_cache_env(s, kernel_cache_namespace(changed)) != paths
        assert kernel_cache_env(s, kernel_cache_namespace(dict(i, **{key: None}))) == {}
    assert kernel_cache_env(s, kernel_cache_namespace(dict(i, deployment_version="manual"))) == {}
    assert kernel_cache_env({}, namespace) == {}


@pytest.mark.parametrize("overlay", [
    {"gpu": ["RTX-PRO-6000", "B200+"]},
    {"gpu": "RTX-PRO-6000:2"},
    {"max_containers": 2},
    {"memory_snapshot": "gpu"},
    {"persistent_kernel_cache": "unknown"},
])
def test_reject_incompatible_cache_configuration(overlay):
    s = dict(spec(), **overlay)
    with pytest.raises(ValueError):
        validate(s)


def test_actual_modal_image_graph_is_constructible():
    # Image definition only: no build/deployment or GPU allocation.
    build_image(spec(), offline=True)

@pytest.mark.parametrize("failure", [None, OSError("cache volume unavailable")])
def test_runtime_launch_passes_cache_env_and_commits_or_falls_back(failure):
    from types import SimpleNamespace
    from runtime.serving.model_runtime import ModelRuntime
    s = spec()
    expected = kernel_cache_env(s, kernel_cache_namespace(identity()))
    with patch("runtime.serving.model_runtime.snapshot_environment", return_value=identity()), \
         patch("runtime.serving.model_runtime.Path.mkdir", side_effect=failure), \
         patch("runtime.serving.model_runtime.subprocess.Popen") as popen, \
         patch("runtime.serving.process_lifecycle.wait_for_health") as health, \
         patch("runtime.serving.modal_setup.model_volume") as volume, \
         patch("runtime.serving.llm_runtime.commit_engine_cache") as commit:
        runtime = SimpleNamespace(spec=s)
        ModelRuntime._prepare_engine(runtime, {"model": Path("/data/model")})
        health.assert_called_once()
        if failure:
            assert "env" not in popen.call_args.kwargs
            assert not runtime.persistent_vllm_cache
            commit.assert_not_called()
        else:
            assert runtime.persistent_vllm_cache
            assert {k: popen.call_args.kwargs["env"][k] for k in expected} == expected
            commit.assert_called_once_with(volume.return_value, "ming-design")
