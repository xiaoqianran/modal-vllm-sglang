"""HTTP range and backend image-workflow contracts (no cloud execution)."""
import http.client
from contextlib import closing
import threading
from pathlib import Path

import pytest

from orchestration import studio_server
from orchestration.studio_media import byte_range
from orchestration.studio_workflows import image_workflows


@pytest.fixture
def media_server(tmp_path, monkeypatch):
    payload = bytes(range(256)) * 3000
    (tmp_path / "movie.mp4").write_bytes(payload)
    (tmp_path / "secret.txt").write_text("private")
    monkeypatch.setattr(studio_server, "OUTPUT", tmp_path)
    server = studio_server.StudioHTTPServer(("127.0.0.1", 0), object())
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server.server_port, payload
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def get(port, path="/movie.mp4", method="GET", **headers):
    with closing(http.client.HTTPConnection("127.0.0.1", port, timeout=5)) as conn:
        conn.request(method, path, headers=headers)
        result = conn.getresponse()
        return result.status, dict(result.getheaders()), result.read()


@pytest.mark.parametrize("header,expected", [("bytes=0-9",(0,9)),("bytes=10-",(10,99)),("bytes=-8",(92,99)),
    ("bytes=90-1000",(90,99)),("bytes=-200",(0,99)),("items=0-2",None),("bytes=0-1,4-5",None),("bytes=abc",None)])
def test_byte_range(header, expected):
    assert byte_range(header, 100) == expected


@pytest.mark.parametrize("header", ["bytes=100-", "bytes=15-10", "bytes=-0"])
def test_unsatisfiable_range(header):
    with pytest.raises(ValueError):
        byte_range(header, 100)


def test_real_http_streaming_and_head(media_server):
    port, payload = media_server
    status, headers, raw = get(port, Range="bytes=250000-520000")
    assert status == 206 and raw == payload[250000:520001]
    assert headers["Content-Range"] == f"bytes 250000-520000/{len(payload)}"
    assert headers["Content-Length"] == str(len(raw))
    assert headers["Accept-Ranges"] == "bytes"
    status, headers, raw = get(port, Range="bytes=-100")
    assert status == 206 and raw == payload[-100:]
    status, headers, raw = get(port, Range="bytes=9999999-")
    assert status == 416 and raw == b"" and headers["Content-Range"] == f"bytes */{len(payload)}"
    status, headers, raw = get(port, method="HEAD")
    assert status == 200 and not raw and headers["Content-Length"] == str(len(payload))
    status, _, raw = get(port, Range="bytes=0-9", **{"If-Range":'"stale"'})
    assert status == 200 and raw == payload
    status, _, raw = get(port)
    assert status == 200 and raw == payload


def test_media_allowlist_preserved(media_server):
    port, _ = media_server
    assert get(port, "/secret.txt")[0] == 404
    assert get(port, "/%2e%2e/movie.mp4")[0] == 404
    assert get(port, "/secret.txt", method="HEAD")[2] == b""


def test_catalog_matches_actual_planner():
    root = studio_server.ROOT
    models = image_workflows(root)
    assert models
    for model in models:
        for mode, workflow in model["workflows"].items():
            canvases = model["canvases"][mode]
            assert canvases
            for tier, ratios in canvases.items():
                for ratio, dims in ratios.items():
                    item = {"id":"001","prompt":"test","seed":42}
                    for field in model["inputs"][mode]:
                        item[field] = {"artifact":{"path":"model-results/test.png","sha256":"a"*64,"size":10}}
                    result = studio_server._plan_from_task({"version":1,"name":"099-canvas-test","workflow":workflow,
                        "render":{"aspect_ratio":ratio,"resolution":tier},"delivery":{"provider":"local"},"items":[item]})
                    assert len(result["jobs"]) == 1
                    params = result["jobs"][0]["params"]
                    if model["kind"] == "image":
                        assert params["size"] == f"{dims[0]}x{dims[1]}"
                    else:
                        assert params["target"]["short_edge"] == min(dims)
                        assert params["target"]["aspect_ratio"] == ratio


def test_ming_native_canvas_contract():
    from orchestration import model_capabilities

    ming = next(model for model in image_workflows(studio_server.ROOT) if model["id"] == "ming-design")
    assert ming["workflows"] == {"t2i": "ming-design-t2i"}
    assert ming["seeds"] == {"t2i": True}
    assert ming["canvases"] == {"t2i": {
        "1k": {"1:1": [1024, 1024]},
        "2k": {"1:1": [2048, 2048], "16:9": [2560, 1440],
               "4:3": [2432, 1824], "2:3": [1664, 2496]},
    }}
    task = {"version": 1, "name": "099-ming-studio-test", "workflow": "ming-design-t2i",
            "delivery": {"provider": "local"},
            "items": [{"id": "001", "prompt": "lake", "seed": 42}]}
    for tier, ratios in ming["canvases"]["t2i"].items():
        for ratio, dims in ratios.items():
            plan = studio_server._plan_from_task({**task, "render": {"resolution": tier, "aspect_ratio": ratio}})
            job = plan["jobs"][0]
            assert job["uses"] == "ming-design.t2i"
            assert job["inputs"] == {"prompt": "lake", "seed": 42}
            assert job["params"]["size"] == f"{dims[0]}x{dims[1]}"
            assert job["params"]["num_inference_steps"] == 12
            assert job["params"]["guidance_scale"] == 1.0
    for tier, ratio in (("4k", "1:1"), ("1k", "16:9"), ("2k", "9:16"), ("2k", "3:4")):
        with pytest.raises(ValueError, match="not a declared native canvas"):
            studio_server._plan_from_task({**task, "render": {"resolution": tier, "aspect_ratio": ratio}})
    assert studio_server._plan_from_task(task)["jobs"][0]["params"]["size"] == "2048x2048"
    no_seed = {**task, "items": [{"id": "001", "prompt": "lake"}]}
    assert studio_server._plan_from_task(no_seed)["jobs"][0]["inputs"]["seed"] == studio_server._plan_from_task(no_seed)["jobs"][0]["inputs"]["seed"]
    for seed in (-1, 2**32):
        with pytest.raises(ValueError):
            studio_server._plan_from_task({**task, "items": [{"id": "001", "prompt": "lake", "seed": seed}]})
    result = studio_server.StudioService().validate({**task, "delivery": {"provider": "huggingface"}})
    assert result["valid"] and result["services"] == ["ming-design"]
    assert result["jobs"] == 1 and result["delivery"]["provider"] == "huggingface"
    with pytest.raises(ValueError):
        model_capabilities.parameters("ming-design.t2i", {"num_inference_steps": 24})
    with pytest.raises(ValueError):
        model_capabilities.parameters("ming-design.t2i", {"guidance_scale": 2.0})


def test_pika_native_video_task_contract():
    pika = next(model for model in image_workflows(studio_server.ROOT) if model["id"] == "pika")
    assert pika["kind"] == "video"
    assert pika["workflows"] == {"t2va": "pika-t2va", "fl2va": "pika-fl2va"}
    assert pika["inputs"] == {"t2va": {}, "fl2va": {"first_frame": 20*1024*1024, "last_frame": 20*1024*1024}}
    assert pika["canvases"]["t2va"]["768p"] == {"16:9": [1344, 768]}
    assert len(pika["canvases"]["t2va"]["480p"]) == 5
    assert pika["controls"]["t2va"]["seconds"] == {"minimum": 5, "maximum": 15, "default": 5}
    task = {"version": 1, "name": "099-pika-studio-test", "workflow": "pika-t2va",
            "render": {"resolution": "768p", "aspect_ratio": "16:9"},
            "delivery": {"provider": "local"}, "items": [{"id":"001","prompt":"lake","seed":17}]}
    for seconds in range(5, 16):
        result = studio_server._plan_from_task({**task, "params": {"seconds": seconds}})
        params = result["jobs"][0]["params"]
        assert params["seconds"] == params["target"]["duration_seconds"] == seconds
        assert params["target"]["short_edge"] == 768
        assert params["target"]["aspect_ratio"] == "16:9"
        assert result["jobs"][0]["inputs"]["seed"] == 17
    for seconds in (4, 16, 5.5):
        with pytest.raises(ValueError):
            studio_server._plan_from_task({**task, "params": {"seconds": seconds}})
    with pytest.raises(ValueError):
        studio_server._plan_from_task({**task, "render": {"resolution":"768p","aspect_ratio":"9:16"}})
    ref = {"artifact": {"path":"workflow-inputs/preview-originals/"+"a"*64,"sha256":"a"*64,"size":123}}
    item = {**task["items"][0], "first_frame": ref, "last_frame": ref}
    frames = {**task, "workflow":"pika-fl2va", "items":[item]}
    result = studio_server._plan_from_task(frames)
    assert result["jobs"][0]["inputs"]["first_frame"]["storage"] == "volume"
    assert result["jobs"][0]["inputs"]["last_frame"]["sha256"] == "a"*64
    with pytest.raises(ValueError, match="Missing input.last_frame"):
        studio_server._plan_from_task({**frames,"items":[{**task["items"][0],"first_frame":ref}]})
    too_large = {"artifact": {**ref["artifact"],"size":20*1024*1024+1}}
    with pytest.raises(ValueError):
        studio_server._plan_from_task({**frames,"items":[{**item,"last_frame":too_large}]})
