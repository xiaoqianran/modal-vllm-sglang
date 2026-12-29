"""Offline protocol/registration tests; never launch a Modal container."""
import asyncio
import json
from pathlib import Path, PurePosixPath
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import httpx
import pytest
from fastapi import FastAPI
from fastapi.responses import StreamingResponse

from runtime.serving.lumine_session_guard import ExclusiveSessionGuard
from runtime.serving import lumine_session_candidate as candidate
from runtime.config.model_cache import command_argv
from runtime.config.model_spec import validate
from runtime.utils.files import read_json

ROOT = Path(__file__).resolve().parents[1]
WHEELS = ROOT / "models/language-005-lumine2-sash-wheels/model.json"
PORTABLE = ROOT / "models/language-005-lumine2-sash/model.json"
HEADER = "X-Modal-Server-Session-Id"
A = {HEADER: "sd-ownerA"}
B = {HEADER: "sd-ownerB"}


def fixture_app():
    native = FastAPI()
    turns = []

    @native.get("/health")
    async def health():
        return {"turns": len(turns), "cached": turns}

    @native.post("/reset")
    async def reset():
        turns.clear()
        return {"status": "ok"}

    @native.post("/v1/chat/completions")
    async def chat():
        turns.append("synthetic")
        return StreamingResponse(iter([b"data: test\n\n", b"data: [DONE]\n\n"]),
                                 media_type="text/event-stream")

    return ExclusiveSessionGuard(native), turns


def test_missing_duplicate_or_invalid_session_fails_without_binding():
    app, turns = fixture_app()

    async def run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                     base_url="http://test") as client:
            for headers in (
                {}, {"Authorization": "Bearer fake-proxy-key"},
                {"Modal-Authorization": "Bearer fake-unvalidated-session"},
                [(HEADER, "sd-ownerA"), (HEADER, "sd-ownerB")],
                {HEADER: "sd-a,sd-b"}, {HEADER: "wrong"},
                {HEADER: "sd-"}, {HEADER: "sd-" + "x" * 129},
            ):
                response = await client.get("/health", headers=headers)
                assert response.status_code == 403
                assert app.owner is None
            response = await client.get("/docs", headers=A)
            assert response.status_code == 404
            assert app.owner is None
            response = await client.get("/health", headers=B)
            assert response.status_code == 200
            assert app.owner == b"sd-ownerB"
    asyncio.run(run())
    assert turns == []


def test_owner_keeps_native_state_and_streaming_without_cross_owner_access():
    app, turns = fixture_app()

    async def run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                     base_url="http://test") as client:
            response = await client.post("/v1/chat/completions", headers=A)
            assert response.status_code == 200
            assert response.headers["content-type"].startswith("text/event-stream")
            assert response.content == b"data: test\n\ndata: [DONE]\n\n"
            assert (await client.get("/health", headers=A)).json()["turns"] == 1
            for method, route in (
                ("GET", "/health"), ("POST", "/reset"), ("POST", "/v1/chat/completions")
            ):
                denied = await client.request(method, route, headers=B)
                assert denied.status_code == 409
                assert "synthetic" not in denied.text
            assert turns == ["synthetic"]
            assert (await client.post("/reset", headers=A)).status_code == 200
            assert (await client.get("/health", headers=A)).json()["turns"] == 0
            # Termination/idle/reset does not unlock the process to a new owner.
            assert (await client.get("/health", headers=B)).status_code == 409
            assert app.owner == b"sd-ownerA"
    asyncio.run(run())


def test_fresh_process_can_accept_new_owner_and_first_claim_is_atomic():
    app, turns = fixture_app()

    async def run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                     base_url="http://test") as client:
            results = await asyncio.gather(
                client.post("/v1/chat/completions", headers=A),
                client.post("/v1/chat/completions", headers=B),
            )
            assert sorted(r.status_code for r in results) == [200, 409]
    asyncio.run(run())
    assert len(turns) == 1
    fresh, _ = fixture_app()

    async def check():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=fresh),
                                     base_url="http://test") as client:
            assert (await client.get("/health", headers=B)).json()["turns"] == 0
    asyncio.run(check())


def test_wrapper_uses_native_startup(monkeypatch):
    mock = SimpleNamespace(app=MagicMock(), main=MagicMock())
    monkeypatch.setitem(sys.modules, "sash", SimpleNamespace(server=mock))
    from runtime.serving.lumine_session_guard import main
    main()
    mock.app.add_middleware.assert_called_once_with(ExclusiveSessionGuard)
    mock.main.assert_called_once_with()


def test_exact_native_argv():
    spec = validate(read_json(WHEELS))
    paths = {"model": PurePosixPath("/data/shared-hf/checkpoint")}
    original = command_argv(spec, paths)
    actual = candidate.guarded_argv(spec, paths)
    expected = original.copy()
    expected[4] = candidate.WRAPPER_MODULE
    assert actual == expected
    assert "--reasoning" in actual


def test_candidate_registration_is_private_single_session_and_no_snapshot():
    import modal
    spec = validate(read_json(WHEELS))
    image = MagicMock()
    image.add_local_file.return_value = image
    vol = MagicMock()
    app = MagicMock()
    app.server.return_value = lambda cls: cls
    with patch.object(candidate.modal, "App", return_value=app) as factory, \
         patch.object(candidate.modal.Volume, "from_name", return_value=vol) as volume, \
         patch.object(candidate, "build_image", return_value=image):
        candidate.create_candidate(WHEELS)
    factory.assert_called_once_with(candidate.APP_NAME)
    assert candidate.APP_NAME != spec["app_name"]
    assert volume.call_args.kwargs["create_if_missing"] is False
    assert vol.with_mount_options.call_args.kwargs["read_only"] is True
    args = app.server.call_args.kwargs
    assert args["min_containers"] == 0 and args["max_containers"] == 1
    assert args["max_concurrency"] == args["target_concurrency"] == 1
    assert args["unauthenticated"] is False
    assert args["enable_memory_snapshot"] is False
    assert args["restrict_modal_access"] is True


def test_invalid_candidate_profiles_fail_closed(tmp_path):
    with pytest.raises(ValueError, match="validated"):
        candidate.create_candidate(PORTABLE)
    spec = read_json(WHEELS)
    spec["memory_snapshot"] = "gpu"
    config = tmp_path / "model.json"
    config.write_text(json.dumps(spec), encoding="utf-8")
    with pytest.raises(ValueError, match="snapshot"):
        candidate.create_candidate(config)


def test_native_process_failure_before_port_raises():
    proc = MagicMock()
    proc.poll.return_value = 2
    proc.returncode = 2
    with pytest.raises(RuntimeError, match="exited"):
        candidate.wait_for_listen(proc, 8000, timeout=1)


def test_actual_sdk_registration_and_explicit_opt_in(monkeypatch):
    import modal
    import runpy
    script = ROOT / "models/language-005-lumine2-sash/sessioned_candidate.py"
    monkeypatch.delenv("LUMINE_SESSIONED_EXPERIMENT", raising=False)
    with pytest.raises(RuntimeError, match="Experimental Sessioned Server"):
        runpy.run_path(str(script))
    monkeypatch.setenv("LUMINE_SESSIONED_EXPERIMENT", "1")
    # A local SDK registration only: no hydration, deploy, HTTP or GPU.
    result = runpy.run_path(str(script))
    assert isinstance(result["app"], modal.App)
    assert isinstance(result["SessionedSash"], modal.Server)


def test_remote_import_keeps_native_classes_callable(monkeypatch):
    import inspect
    import modal
    import runpy
    monkeypatch.delenv("LUMINE_CPU_PROBE_APP", raising=False)
    monkeypatch.setattr(modal, "is_local", lambda: False)
    result = runpy.run_path(str(ROOT / "tools/lumine_session_cpu_probe.py"))
    assert inspect.isclass(result["Probe"])
    assert "app" not in result
    assert inspect.isclass(candidate.SessionedSash)


def test_deterministic_same_owner_overlap_with_native_like_slot():
    """ASGI scheduling fixture, not native GPU proof. Second request starts only after A holds slot."""
    import threading
    from fastapi import HTTPException
    native=FastAPI()
    slot=threading.Lock()
    entered=asyncio.Event()
    release=asyncio.Event()

    @native.post("/v1/chat/completions")
    async def chat():
        if not slot.acquire(blocking=False):
            raise HTTPException(409,"Model inference slot is busy")
        try:
            entered.set()
            await asyncio.wait_for(release.wait(),timeout=3)
            return {"ok":True}
        finally:
            slot.release()

    async def run():
        app=ExclusiveSessionGuard(native)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url="http://test") as client:
            pending=asyncio.create_task(client.post("/v1/chat/completions",headers=A))
            try:
                await asyncio.wait_for(entered.wait(),timeout=1)
                assert slot.locked() and not pending.done()
                second=await asyncio.wait_for(client.post("/v1/chat/completions",headers=A),timeout=1)
                assert second.status_code==409
                assert second.json()["detail"]=="Model inference slot is busy"
            finally:
                release.set()
            assert (await pending).status_code==200
            assert not slot.locked()
    asyncio.run(run())

def test_native_overlap_probe_dispatches_same_owner_second_request():
    import threading
    from fastapi import HTTPException, Request
    from runtime.serving.lumine_native_overlap import OverlapProbe, REQUEST_ID
    native=FastAPI()
    slot=threading.Lock()
    actual=[]
    async def predecode(body):
        assert slot.locked()
        actual.append(body)
    server=SimpleNamespace(app=native, _request_slot_lock=slot,
                           _predecode_user_image_maybe_async=predecode)
    # Request annotation needs global resolution if FastAPI uses postponed typing.
    @native.post("/v1/chat/completions")
    async def chat(request: Request):
        body=await request.json()
        if not slot.acquire(blocking=False):
            raise HTTPException(409,"Model inference slot is busy")
        try:
            await server._predecode_user_image_maybe_async(body)
            return {"ok":True}
        finally:
            slot.release()
    OverlapProbe(server).install()
    native.add_middleware(ExclusiveSessionGuard)
    async def run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=native),base_url="http://test") as client:
            response=await client.post("/v1/chat/completions",
                headers={**A,"x-evaluation-request-id":REQUEST_ID.decode()},json={"frame":"synthetic"})
            assert response.status_code==200 and not slot.locked()
            proof=json.loads(response.headers["x-evaluation-native-overlap"])
            assert proof["ok"] and proof["status"]==409
            assert proof["held_before"] and proof["held_after"]
            assert proof["end_ns"]>=proof["start_ns"]
            assert proof["detail"]=="Model inference slot is busy"
            assert actual==[{"frame":"synthetic"}] # B never reaches predecode
            ordinary=await client.post("/v1/chat/completions",headers=A,json={"frame":"next"})
            assert ordinary.status_code==200 and "x-evaluation-native-overlap" not in ordinary.headers
            assert actual[-1]=={"frame":"next"}
            denied=await client.post("/v1/chat/completions",
                headers={**B,"x-evaluation-request-id":REQUEST_ID.decode()},json={})
            assert denied.status_code==409 and "x-evaluation-native-overlap" not in denied.headers
    asyncio.run(run())
