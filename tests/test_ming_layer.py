"""Offline SGLang Ming layer request and artifact contracts; no cloud/GPU."""
import base64
import hashlib
import importlib.util
import io
from pathlib import Path

import httpx
import pytest
from PIL import Image

from runtime.config.catalog import catalog
from runtime.config.model_spec import validate
from runtime.serving.ming_layer import decode_layers, decompose_http, kernel_cache_env, request_fields, store_layers
from runtime.utils.files import read_json

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "models/image-003-ming-image-design-layer-sglang"


def png(mode="RGBA", value=(255, 0, 0, 80), size=(12, 8)):
    value = Image.new(mode, size, value)
    data = io.BytesIO()
    value.save(data, format="PNG")
    return data.getvalue()


def response(*images):
    return {"data": [{"b64_json": base64.b64encode(image).decode()} for image in images]}


def test_multipart_order_and_rgba_roundtrip(tmp_path):
    src, first, second = png(), png(value=(0, 0, 255, 127)), png(value=(0, 255, 0, 255))
    fields = request_fields("Layer 1: blue. Layer 2: green.", 2, 512, 42)
    def handler(req):
        assert req.method == "POST"
        assert req.url == httpx.URL("http://127.0.0.1:30000/v1/images/edits")
        body = req.read()
        assert b'name="num_layers"\r\n\r\n2\r\n' in body
        assert b'name="n"\r\n\r\n1\r\n' in body
        assert b'name="size"\r\n\r\n512x512\r\n' in body
        assert b'name="response_format"\r\n\r\nb64_json\r\n' in body
        assert src in body
        return httpx.Response(200, json=response(first, second))
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        layers = decompose_http(30000, src, fields, timeout=1, client=client)
    assert [item[0] for item in layers] == [first, second]
    out = tmp_path / "output"
    manifest = store_layers(out, layers, receipt={"path": "/model-results/ming-design-layer/run"})
    assert manifest["order"] == "front-to-back"
    assert sorted(p.name for p in out.iterdir()) == ["layer_01.png", "layer_02.png", "manifest.json"]
    for name, content, entry, alpha in zip(("layer_01.png", "layer_02.png"), (first, second), manifest["layers"], (127, 255)):
        assert (out / name).read_bytes() == content
        assert entry["sha256"] == hashlib.sha256(content).hexdigest()
        assert entry["mode"] == "RGBA"
        with Image.open(out / name) as im:
            assert im.getpixel((0, 0))[-1] == alpha
    assert read_json(out / "manifest.json") == manifest
    with pytest.raises(FileExistsError):
        store_layers(out, layers, receipt={})


@pytest.mark.parametrize("body", [
    {"data": []}, {"data": [{"b64_json": "bad!"}, {"b64_json":"bad!"}]},
    response(png()), response(png(), png(mode="RGB", value=(0,0,0))),
    response(png(), png(size=(12, 9))), response(png(), png(), png()),
])
def test_incomplete_or_invalid_response(body):
    with pytest.raises((ValueError, TypeError)):
        decode_layers(body, 2)


@pytest.mark.parametrize("args", [
    ("", 0, 512, 42), ("", 1, 513, 42), ("", 2, 512, -1),
    ("Decompose this image into 3 layers.", 2, 512, 42),
    ("Number of layers: 3", 2, 512, 42),
])
def test_request_constraints(args):
    with pytest.raises(ValueError):
        request_fields(*args)


def test_manifest_app_lock_and_default():
    spec = validate(read_json(FOLDER / "model.candidate.json"))
    assert spec["gpu"] == "RTX-PRO-6000"
    assert spec["memory_snapshot"] == "off"
    assert spec["uv_only_binary"] is True
    lock = (ROOT / "runtime/serving/locks" / spec["uv_requirements"]).read_text()
    assert "sglang==1.0.1" in lock and "torch==2.15.0+cu134" in lock
    assert "flashinfer_jit_cache_sm120f-0.7.7%2Bcu134" in lock
    assert "flashinfer_jit_cache-0.7.7%2Bcu134" not in lock
    assert any("--no-deps --require-hashes" in cmd and "flashinfer_jit_cache-0.7.7%2Bcu134" in cmd for cmd in spec["build_commands"])
    assert any("get_jit_cache_providers()" in cmd for cmd in spec["build_commands"])
    assert "diffusers==0.37.0" in lock
    assert catalog("image-003")["directory"] == "image-003-ming-image-design"
    module = importlib.util.spec_from_file_location("ming_layer_app", FOLDER / "app.py")
    app = importlib.util.module_from_spec(module)
    module.loader.exec_module(app)
    assert app.app.name == "008-ming-image-design-layer"


def test_kernel_cache_recipe_and_hardware_isolation():
    spec = validate(read_json(FOLDER / "model.candidate.json"))
    identity = dict(spec_hash="spec", gpu_name="RTX PRO 6000", driver_version="driver",
                    cpu_model="cpu", cpu_flags_hash="flags")
    original = kernel_cache_env(spec, identity, "recipe")
    assert len(set(original.values())) == 6
    assert original == kernel_cache_env(spec, identity, "recipe")
    assert original != kernel_cache_env(spec, identity, "other")
    assert original != kernel_cache_env(spec, identity | {"gpu_name":"H200"}, "recipe")
    assert not kernel_cache_env(spec, identity | {"cpu_flags_hash":None}, "recipe")


def test_worker_start_failure_returns_via_method_without_enter_retry(monkeypatch):
    from runtime.serving.ming_layer import MingLayer
    worker = MingLayer()
    def fail():
        raise RuntimeError("injected startup failure")
    monkeypatch.setattr(worker, "_start_engine", fail)
    worker.initialize()
    assert worker.start_error == "RuntimeError: injected startup failure"
    assert worker.process is None


def test_recipe_identity_resolves_on_client(monkeypatch):
    from runtime.serving import ming_layer
    from runtime.serving.versioned_image import recipe_identity
    spec = validate(read_json(FOLDER / "model.candidate.json"))
    original = ming_layer.build_image
    recorded = []
    def capture(image_spec, **kwargs):
        recorded.append(image_spec["env"]["MING_LAYER_RECIPE_ID"])
        return original(image_spec, **kwargs)
    monkeypatch.setattr(ming_layer, "build_image", capture)
    ming_layer.create_app(FOLDER / "model.candidate.json")
    assert recorded == [recipe_identity(spec)]


@pytest.mark.parametrize("recipe", ["a" * 64, ""])
def test_remote_worker_starts_without_modal_distribution_metadata(monkeypatch, tmp_path, recipe):
    """A real Modal worker injects its SDK without installed distribution metadata."""
    from importlib.metadata import PackageNotFoundError
    from unittest.mock import Mock
    from runtime.serving import ming_layer, model_runtime, versioned_image
    from runtime.telemetry import sampler

    spec = validate(read_json(FOLDER / "model.candidate.json"))
    def missing_metadata(_):
        raise PackageNotFoundError("modal")
    monkeypatch.setattr(versioned_image, "version", missing_metadata)
    monkeypatch.setenv("MING_LAYER_RECIPE_ID", recipe)
    monkeypatch.setattr(ming_layer, "read_json", lambda _: spec)
    monkeypatch.setattr(ming_layer, "model_volume", Mock())
    monkeypatch.setattr(ming_layer.subprocess, "check_output",
                        lambda *a, **kw: "RTX PRO 6000, 98304")
    monkeypatch.setattr(ming_layer, "verify_cache",
                        lambda *a, **kw: ({"model": tmp_path}, "verified"))
    monkeypatch.setattr(Path, "symlink_to", lambda *a, **kw: None)
    monkeypatch.setattr(ming_layer, "command_argv", lambda *a: ["sglang"])
    monkeypatch.setattr(sampler, "ResourceMonitor", Mock())
    monkeypatch.setattr(model_runtime, "snapshot_environment", lambda _: {"gpu_name": "PRO6000"})
    cache = Mock(return_value={})
    monkeypatch.setattr(ming_layer, "kernel_cache_env", cache)
    monkeypatch.setattr(ming_layer.subprocess, "Popen", Mock())
    monkeypatch.setattr(ming_layer, "wait_for_health", Mock())
    monkeypatch.setattr(ming_layer, "stop_process", Mock())
    worker = ming_layer.MingLayer()
    worker.initialize()
    assert worker.start_error is None
    assert worker.cache_fingerprint == "verified"
    if recipe:
        cache.assert_called_once_with(spec, {"gpu_name": "PRO6000"}, recipe)
    else:
        cache.assert_not_called()
    worker.resources.thread.is_alive.return_value = False
    worker._stop_engine()


def test_quality_default_native_aspect_contract():
    from runtime.serving.ming_layer import DEFAULT_RESOLUTION, source_size, validate_output_canvas
    assert DEFAULT_RESOLUTION == 1024
    assert request_fields("", 2, DEFAULT_RESOLUTION, 42)["size"] == "1024x1024"
    assert source_size(png(size=(16, 4))) == (16, 4)
    assert source_size(png(size=(4, 16))) == (4, 16)
    for size in ((17, 4), (4, 17)):
        with pytest.raises(ValueError, match="aspect ratio"):
            source_size(png(size=size))
    validate_output_canvas((1152, 864), (1200, 900), 1024)
    validate_output_canvas((1001, 701), (1024, 717), 1024)
    validate_output_canvas((512, 512), (1024, 1024), 1024)
    with pytest.raises(ValueError, match="aspect ratio"):
        validate_output_canvas((1152, 864), (1024, 1024), 1024)
    with pytest.raises(ValueError, match="working resolution"):
        validate_output_canvas((512, 512), (512, 512), 1024)
