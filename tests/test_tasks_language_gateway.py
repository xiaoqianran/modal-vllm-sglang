import httpx
from fastapi.testclient import TestClient
from pipeline import language_api
from pipeline.control_api import build_api, ROUTES


def test_language_gateway(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "local-test")
    api = language_api.attach(build_api({}, {}, None, backend=object()))
    async def lookup(row):
        return "https://upstream.modal.run" if row[0].startswith("023-") else None
    monkeypatch.setattr(language_api, "endpoint", lookup)
    async def send(self, req, **kwargs):
        assert req.headers["authorization"] == "Bearer local-test"
        assert req.url.path == "/v1/chat/completions"
        return httpx.Response(200, content=b"data: OK\n\ndata: [DONE]\n\n")
    monkeypatch.setattr(httpx.AsyncClient, "send", send)
    with TestClient(api) as c:
        assert c.get("/v1/models").status_code == 401
        for route in ROUTES.values():
            assert c.post(route, json={}).status_code == 422
        c.headers["Authorization"] = "Bearer local-test"
        models = c.get("/v1/models").json()["data"]
        assert {m["id"] for m in models} == {"qwen4-35b-a3b", "muse-glimmer-1.5-30b", "hy4.1-flash"}
        for model in models:
            r = c.post("/v1/chat/completions", json={"model": model["id"], "stream": True})
            if model["id"] == "qwen4-35b-a3b":
                assert r.status_code == 200 and "[DONE]" in r.text
            else:
                assert r.status_code == 503
        assert c.post("/v1/chat/completions", json={"model":"missing"}).status_code == 404


def test_language_rejects_archived_stateful_and_untrusted_endpoint(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "local-test")
    calls = []
    async def lookup(row):
        return "https://upstream.modal.run.evil.example"
    async def send(self, req, **kwargs):
        calls.append(req)
        raise AssertionError("must not send credentials")
    monkeypatch.setattr(language_api, "endpoint", lookup)
    monkeypatch.setattr(httpx.AsyncClient, "send", send)
    api = language_api.attach(build_api({}, {}, None, backend=object()))
    with TestClient(api) as client:
        payload = {"model": "qwen4-35b-a3b", "messages": []}
        assert client.post("/v1/chat/completions", json=payload).status_code == 401
        client.headers["Authorization"] = "Bearer local-test"
        assert client.post("/v1/chat/completions", json=payload).status_code == 503
        for name in ("LumineResearch/Lumine2", "qwen3.8-27b:qwen3.8-27B-pi"):
            assert client.post("/v1/chat/completions", json={"model": name}).status_code == 404
        assert calls == []
