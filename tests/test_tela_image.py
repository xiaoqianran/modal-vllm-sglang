"""Offline contract: local HTTP engine fixture, real Studio discovery, Task and publication."""
import base64
import hashlib
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from contextlib import contextmanager
from unittest.mock import Mock, patch

import pytest

from orchestration.sdk import item_for, model_specs
from orchestration.studio_workflows import image_workflows
from pipeline.s01_build_plan import build_plan
from runtime.config.model_cache import command_argv
from runtime.config.model_spec import ROOT
from runtime.serving import inference_gateway
from runtime.serving.inference_execution import execute
from runtime.tasks.task_spec import result_prefix
from tools.download_models import plan as prepare_plan

# Lossless 1px fixture, not GPU output.
PNG = base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+a55sAAAAASUVORK5CYII=")
SERVICE = "minimax-tela"


def test_model_contract_and_cpu_download_plan():
    spec = model_specs()[SERVICE]
    model = next(m for m in image_workflows(ROOT) if m["id"] == SERVICE)
    assert model["workflows"] == {"t2i": "minimax-tela-t2i"}
    assert model["canvases"]["t2i"] == {"2k": {"16:9": [2048, 1152]}}
    assert spec["readiness_path"] == "/readyz"
    assert spec["app_name"] != "010-minimax-h3-tela"  # original benchmark is independent
    plan = prepare_plan(spec)
    assert plan["base"] is None  # existing shared model-store snapshot namespace
    assert len(plan["sources"]) == 2
    assert all(len(s["revision"]) == 40 for s in plan["sources"])
    files = set(spec["cache"]["required_files"])
    encoder = spec["components"]["encoder"]
    argv = command_argv(spec, {"model": "/data/test-diT", "encoder": "/data/test-encoder"})
    assert {argv[argv.index(k) + 1] for k in ("--checkpoint", "--image-vae")} == {
        "/data/test-diT/" + f for f in files}
    assert argv[argv.index("--text-encoder") + 1] == "/data/test-encoder/" + encoder["required_files"][0]


@contextmanager
def server(handler):
    with ThreadingHTTPServer(("127.0.0.1", 0), handler) as srv:
        thread = Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        thread.start()
        try:
            yield srv.server_port
        finally:
            srv.shutdown()
            thread.join(2)


@pytest.mark.parametrize("bad_response", [False, True])
def test_task_through_gateway_publishes_or_stays_uncertain(tmp_path, monkeypatch, bad_response):
    seen = []

    class Engine(BaseHTTPRequestHandler):
        def do_POST(self):
            assert self.path == "/v1/images/generations"
            seen.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            result = "incomplete!" if bad_response else base64.b64encode(PNG).decode()
            body = json.dumps({"data": [{"b64_json": result}]}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    plan = build_plan(ROOT / "tasks/041-minimax-tela-smoke.json")
    assert len(plan["jobs"]) == 1
    job = plan["jobs"][0]
    spec = model_specs()[SERVICE]
    item = item_for(tmp_path, job, {}, spec, None)
    prefix = result_prefix(spec, "test", "test", "t2i")
    volume = Mock()
    with server(Engine) as engine, server(inference_gateway.Handler) as gateway:
        spec.update(port=engine, proxy_port=gateway)
        monkeypatch.setattr(inference_gateway, "SPEC", spec)
        monkeypatch.setattr(inference_gateway, "UPSTREAM", f"http://127.0.0.1:{engine}")
        with patch("runtime.serving.inference_execution.Path",
                   side_effect=lambda p: tmp_path if p == "/data" else Path(p)):
            def generate():
                return next(execute(spec, [item], prefix, volume, cache_fingerprint="fixture"))
            if bad_response:
                with pytest.raises(ValueError):
                    generate()
                with pytest.raises(RuntimeError, match="Uncertain submission"):
                    generate()
            else:
                row = generate()
                assert row["status"] == "completed" and generate() == row
                assert row["sha256"] == hashlib.sha256(PNG).hexdigest()
                assert (tmp_path / prefix / row["file"]).read_bytes() == PNG
    assert seen == [{"prompt": item["prompt"], "seed": 42, "size": "2048x1152",
                     "response_format": "b64_json", "output_format": "png", "n": 1}]


@pytest.mark.parametrize("override", [
    {"model": "another-checkpoint"}, {"n": 2}, {"n": True}, {"size": "32x32"},
    {"refs": ["local.png"]}, {"seed": False},
])
def test_bound_model_rejects_other_render_requests(override):
    spec = model_specs()[SERVICE]
    with pytest.raises(ValueError):
        inference_gateway.bound_image_payload({"prompt": "boat", "seed": 1, **override}, spec)
