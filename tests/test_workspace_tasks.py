import threading
import time
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import MagicMock, patch
import pytest
from fastapi.testclient import TestClient
from pipeline.control_api import build_api, ROUTES
from orchestration.sdk import model_specs


class Jobs(dict):
    def __init__(self):
        super().__init__()
        self.lock = threading.Lock()

    def put(self, key, value, *, skip_if_exists):
        assert skip_if_exists
        with self.lock:
            if key in self:
                return False
            self[key] = value
            return True


@pytest.fixture
def control():
    jobs, volume, backend = Jobs(), MagicMock(), MagicMock()
    backend.submit.return_value = "fc-test"
    specs = model_specs()
    with patch("pipeline.control_api.remote_cache_fingerprint", return_value="fp"):
        def make():
            return TestClient(build_api(specs, jobs, volume, backend=backend))
        with make() as client:
            yield client, jobs, volume, backend, make


def test_routes(control):
    client, jobs, volume, backend, _ = control
    for kind, path in ROUTES.items():
        assert client.post(path, json={}).status_code == 422
        r = client.post(path, json={"prompt":"test"})
        assert r.status_code == 202, r.text
        assert r.json()["service"] == {"image":"moss", "video":"pika", "audio":"ace-music"}[kind]
        task = r.json()["id"]
        route = "/v1/tasks/" + task
        assert r.headers["location"] == route
        backend.poll.return_value = None
        assert client.get(route).headers["retry-after"] == "2"
        assert client.get(route+"/content").status_code == 409
        backend.poll.return_value = {"status":"completed","file":task+".png"}
        assert client.get(route).json()["status"] == "completed"
        volume.read_file.return_value = iter([b"re", b"sult"])
        assert client.get(route+"/content").content == b"result"
    assert client.get("/v1/tasks/unknown").status_code == 404
    assert backend.submit.call_count == 3


def test_concurrent_replay_two_pools(control):
    client, jobs, _, backend, make = control
    headers = {"Idempotency-Key":"scene-007"}
    path = ROUTES["video"]
    def slow(*args):
        time.sleep(.08)
        return "fc-1"
    backend.submit.side_effect = slow
    with make() as other, ThreadPoolExecutor(12) as pool:
        def post(i):
            return (client if i%2 else other).post(path, json={"prompt":"test"}, headers=headers)
        results = list(pool.map(post, range(48)))
    assert all(r.status_code == 202 for r in results)
    assert len({r.json()["id"] for r in results}) == 1
    assert client.post(path, json={"prompt":"changed"}, headers=headers).status_code == 409
    assert backend.submit.call_count == 1


def test_uncertain_never_replays(control):
    client, jobs, _, backend, _ = control
    backend.submit.side_effect = TimeoutError()
    backend.poll.return_value = None
    def send():
        return client.post(ROUTES["image"], json={"prompt":"test"}, headers={"Idempotency-Key":"retry"})
    r = send()
    assert send().json() == r.json()
    assert client.get(r.headers["location"]).json()["status"] == "uncertain"
    assert backend.submit.call_count == 1


def test_poll_fan_in(control):
    client, _, _, backend, _ = control
    path = client.post(ROUTES["image"], json={"prompt":"test"}).headers["location"]
    def poll(row):
        time.sleep(.15)
        return None
    backend.poll.side_effect = poll
    with ThreadPoolExecutor(12) as pool:
        results = list(pool.map(lambda _: client.get(path), range(12)))
    assert all(r.json()["status"] == "pending" for r in results)
    assert backend.poll.call_count < 12
    before = backend.poll.call_count
    client.get(path)
    assert backend.poll.call_count == before + 1


def test_slow_downloads_leave_queries_available(control):
    client, _, volume, backend, _ = control
    r = client.post(ROUTES["video"], json={"prompt":"test"})
    path = r.headers["location"]
    backend.poll.return_value = {"status":"completed","file":r.json()["id"]+".mp4"}
    barrier = threading.Barrier(5, timeout=6)
    release = threading.Event()
    def stream(*args):
        barrier.wait()
        release.wait(6)
        yield b"test"
    volume.read_file.side_effect = stream
    with ThreadPoolExecutor(4) as pool:
        futures = [pool.submit(client.get,path+"/content") for _ in range(4)]
        try:
            barrier.wait()
            assert client.get(path+"/content").status_code == 429
            assert client.get(path).status_code == 200
        finally:
            release.set()
        assert all(f.result().content == b"test" for f in futures)


def test_legacy(control):
    client, jobs, _, _, _ = control
    jobs["a"*32] = ("legacy","fc-test")
    with patch("pipeline.control_api.remote_record", return_value={"status":"completed"}):
        assert client.get("/v1/tasks/"+"a"*32).json()["status"] == "completed"


@pytest.mark.parametrize("committed", [True, False])
def test_lost_index_reply_recovers_sdk_receipt(committed):
    from orchestration.sdk import Backend
    from orchestration.submissions import SubmissionLedger

    class Index(Jobs):
        def __setitem__(self, key, value):
            if value["status"] == "submitted":
                if committed:
                    super().__setitem__(key, value)
                raise TimeoutError()
            super().__setitem__(key, value)

    jobs = Index()
    backend = Backend()
    backend._submission_ledger = SubmissionLedger(Jobs())
    backend.modal = MagicMock()
    spawn = backend.modal.Cls.from_name.return_value.return_value.generate_one.spawn
    spawn.return_value.object_id = "fc-accepted"
    backend.modal.FunctionCall.from_id.return_value.get.side_effect = TimeoutError()
    with patch("pipeline.control_api.remote_cache_fingerprint", return_value="fp"), patch(
        "orchestration.sdk.remote_record", return_value=None
    ), TestClient(build_api(model_specs(), jobs, backend.volume, backend=backend)) as client:
        def post():
            return client.post(ROUTES["image"], json={"prompt": "test"},
                               headers={"Idempotency-Key": "lost-reply"})
        first = post()
        assert first.status_code == 202
        ident = first.json()["id"]
        assert ("call_id" in jobs[ident]) == committed
        assert client.get(first.headers["location"]).json()["status"] == "pending"
        backend.modal.FunctionCall.from_id.assert_called_once_with("fc-accepted")
        assert post().json()["id"] == ident
        spawn.assert_called_once()
