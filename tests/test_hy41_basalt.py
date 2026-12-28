"""Offline profile contracts: no service registration or model transfer."""
from pathlib import Path, PurePosixPath
from unittest.mock import patch
import pytest
from runtime.config.catalog import catalog
from runtime.config.model_cache import command_argv
from runtime.config.model_spec import validate
from runtime.serving.modal_setup import runtime_image
from runtime.utils.files import read_json

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models/030-hy41-flash-basalt/model.json"

def test_hy41_single_blackwell_profile():
    spec = validate(read_json(MODEL))
    assert catalog("030", profile="basalt") == catalog("030")
    assert spec["model"] == "jesdga/Hy4.1-flash-Basalt"
    assert spec["revision"] == "1386b3f246767544392aa8f3c6ee0312dfd8689a"
    assert spec["gpu"] == "RTX-PRO-6000" and spec["memory"] == 131072
    assert "sha256:cd530dd9b42a4866c2480b21cad7db0ff7b9c5b48c36455e7284328922963367" in spec["image"]
    assert any("45e8a619fe1e4af994dc02286d91049dcde74857" in x for x in spec["build_commands"])
    assert any("-DCMAKE_CUDA_ARCHITECTURES=120 -DBASALT_MODELS=hy4flash" in x for x in spec["build_commands"])
    a=command_argv(spec, {"model":PurePosixPath("/data/test")})
    assert a[:3] == ["/opt/basalt/bin/basalt","serve","/data/test/Hy4.1-flash-NVFP4.basalt"]
    for k,v in {"--gpu":"0","--kv":"fp16","--max-context":"8192","--max-running":"1","--spec":"8",
                "--suffix-draft":"0","--ple-io":"ram","--vision":"off","--health-loading":"503"}.items():
        assert a[a.index(k)+1] == v
    for n in ("022-muse-glimmer-15-basalt","023-qwen4-35b-basalt"):
        old=validate(read_json(ROOT/"models"/n/"model.json"))
        for field in ("service","cache_directory","app_name","endpoint_label","model"):
            assert spec[field]!=old[field]

def test_registry_python_is_explicit_and_existing_images_unchanged():
    with patch("runtime.serving.modal_setup.modal.Image.from_registry") as factory:
        runtime_image("nvidia/cuda:13.4.3-devel-ubuntu24.04",env={},python_version="3.12",attach_runtime_source=False)
        factory.assert_called_once_with("nvidia/cuda:13.4.3-devel-ubuntu24.04",add_python="3.12")
    with patch("runtime.serving.modal_setup.modal.Image.from_registry") as factory:
        runtime_image("some/python-base",env={},attach_runtime_source=False)
        factory.assert_called_once_with("some/python-base")
    profile=read_json(MODEL)
    with pytest.raises(ValueError,match="Registry Python injection"):
        validate({**profile,"image":"modal:im-Abc","python_version":"3.12"})
    with pytest.raises(ValueError,match="Registry Python injection"):
        validate({**profile,"python_version":"latest"})


def test_native_loaded_health_fails_closed():
    from unittest.mock import Mock
    from runtime.serving.process_lifecycle import wait_for_health
    p=Mock()
    p.poll.return_value=None
    resp=Mock()
    resp.__enter__=Mock(return_value=resp)
    resp.__exit__=Mock(return_value=None)
    resp.status=200
    resp.read.return_value=b'{"status":"ok","loaded":false,"loading":false}'
    with patch("runtime.serving.process_lifecycle.urllib.request.urlopen", return_value=resp):
        with pytest.raises(RuntimeError,match="model loading failed"):
            wait_for_health(p,"http://127.0.0.1:8000/health",timeout=1,require_loaded=True)
        resp.read.return_value=b'{"status":"ok","loaded":true,"loading":false}'
        wait_for_health(p,"http://127.0.0.1:8000/health",timeout=1,require_loaded=True)
    spec=read_json(MODEL)
    assert spec["health_requires_loaded"] is True
    with pytest.raises(ValueError,match="health_requires_loaded"):
        validate({**spec,"health_requires_loaded":"true"})
