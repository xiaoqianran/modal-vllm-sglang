from hashlib import sha256
import pytest
from unittest.mock import MagicMock
from fastapi.testclient import TestClient

from pipeline.control_api import build_api
from runtime.delivery import r2
from modal_benchmark.transfer.s3 import object_key


TASK = "a" * 32
PREFIX = "model-results/moss/api/" + TASK
ENDPOINT = "https://" + "b" * 32 + ".r2.cloudflarestorage.com"
BUCKET = "private-originals"
DATA = b"\x89PNG\r\n\x1a\n" + b"original" * 8
RECORD = {"id": TASK, "file": TASK + ".png", "bytes": len(DATA),
          "sha256": sha256(DATA).hexdigest(), "status": "completed"}
ART = r2.checked_artifact(TASK, PREFIX, RECORD, "image")


class Registry(dict):
    def put(self, key, row, *, skip_if_exists):
        if key in self and skip_if_exists:
            return False
        self[key] = row
        return True


def test_opt_in_endpoint_deduplicates_and_falls_back(monkeypatch):
    registry, store, spawn = Registry(), MagicMock(), MagicMock()
    delivery = r2.R2Delivery(registry, store, spawn, endpoint=ENDPOINT, bucket=BUCKET,
                             clock=lambda: 1000)
    backend, volume = MagicMock(), MagicMock()
    backend.poll.return_value = RECORD
    jobs = {TASK: {"prefix": PREFIX, "call_id": "fc-test"}}
    route = "/v1/tasks/" + TASK
    with TestClient(build_api({}, jobs, volume, backend=backend, r2=delivery)) as client:
        assert client.get(route + "/delivery").json()["transport"] == "http"
        spawn.assert_not_called()
        assert client.post(route + "/prepare-r2").json()["state"] == "queued"
        assert client.post(route + "/prepare-r2").json()["state"] == "queued"
        spawn.assert_called_once()
        key = object_key(ART["sha256"], ART["size"])
        receipt = {"key": key, "sha256": ART["sha256"], "size": ART["size"], "etag": "verified"}
        registry[("ready", key)] = receipt
        signed = ENDPOINT + "/" + BUCKET + "/" + key + "?signature=fixture"
        store.sign_get.return_value = signed
        res = client.get(route + "/delivery")
        assert res.headers["cache-control"] == "private, no-store"
        assert res.json()["url"] == signed and res.json()["transport"] == "r2"
        assert res.json()["fallback_url"] == route + "/content"
        assert res.json()["expires_in"] == r2.URL_TTL
        store.sign_get.assert_called_once_with(receipt, expires=r2.URL_TTL)
        store.sign_get.return_value = "https://untrusted.invalid/file?x=1"
        assert client.get(route + "/delivery").json()["transport"] == "http"
        store.sign_get.side_effect = OSError("expired object")
        assert client.get(route + "/delivery").json()["transport"] == "http"
        assert client.get("/v1/tasks/" + "b" * 32 + "/delivery").status_code == 404
        backend.poll.return_value = {**RECORD, "id": "b" * 32}
        assert client.post(route + "/prepare-r2").status_code == 502
        spawn.assert_called_once()
        volume.read_file.assert_not_called()


def test_disabled_never_spawns():
    backend, volume = MagicMock(), MagicMock()
    backend.poll.return_value = RECORD
    with TestClient(build_api({}, {TASK: {"prefix": PREFIX, "call_id": "fc-test"}}, volume,
                              backend=backend)) as client:
        route = "/v1/tasks/" + TASK
        assert client.get(route + "/delivery").json()["transport"] == "http"
        assert client.post(route + "/prepare-r2").status_code == 503


def test_original_worker_rechecks_receipt_and_expiry(monkeypatch, tmp_path):
    registry, store, spawn = Registry(), MagicMock(), MagicMock()
    delivery = r2.R2Delivery(registry, store, spawn, endpoint=ENDPOINT, bucket=BUCKET,
                             clock=lambda: 1000)
    assert delivery.request(TASK, ART) == "queued"
    task, artifact, slot, token = spawn.call_args.args
    path = tmp_path / ART["path"]
    path.parent.mkdir(parents=True)
    path.write_bytes(DATA)
    key = object_key(ART["sha256"], ART["size"])
    monkeypatch.setattr(r2, "remote_record", lambda *args: dict(RECORD))
    store.prepare.return_value = {"key": key, "size": len(DATA),
                                  "sha256": ART["sha256"], "etag": "verified"}
    assert r2.prepare_original(registry, store, object(), tmp_path, task, artifact, slot,
                               "wrong", clock=lambda: 1001) == "expired"
    assert r2.prepare_original(registry, store, object(), tmp_path, task, artifact, slot,
                               token, clock=lambda: 2001) == "expired"
    store.prepare.assert_not_called()
    assert r2.prepare_original(registry, store, object(), tmp_path, task, artifact, slot,
                               token, clock=lambda: 1001) == "ready"
    assert registry[("ready", key)] == store.prepare.return_value
    store.prepare.assert_called_once()
    assert r2.prepare_original(registry, store, object(), tmp_path, task, artifact, slot,
                               token, clock=lambda: 1002) == "expired"


def test_changed_record_does_not_publish(monkeypatch, tmp_path):
    registry, store, spawn = Registry(), MagicMock(), MagicMock()
    delivery = r2.R2Delivery(registry, store, spawn, endpoint=ENDPOINT, bucket=BUCKET,
                             clock=lambda: 1000)
    delivery.request(TASK, ART)
    task, artifact, slot, token = spawn.call_args.args
    monkeypatch.setattr(r2, "remote_record", lambda *args: {**RECORD, "sha256": "f" * 64})
    assert r2.prepare_original(registry, store, object(), tmp_path, task, artifact, slot,
                               token, clock=lambda: 1001) == "failed"
    store.prepare.assert_not_called()
    assert not any(key[0] == "ready" for key in registry)


def test_config_default_and_shared_or_distinct_secrets(monkeypatch):
    monkeypatch.delenv("R2_DELIVERY_ENABLED", raising=False)
    assert r2.config() is None
    assert r2.deployment_options(MagicMock(), MagicMock()) == {}
    monkeypatch.setenv("R2_DELIVERY_ENABLED", "1")
    monkeypatch.setenv("R2_DELIVERY_BUCKET", BUCKET)
    monkeypatch.setenv("R2_DELIVERY_ENDPOINT", ENDPOINT)
    monkeypatch.setenv("R2_DELIVERY_READER_SECRET", "read")
    monkeypatch.setenv("R2_DELIVERY_WRITER_SECRET", "write")
    assert r2.config()["R2_DELIVERY_BUCKET"] == BUCKET
    monkeypatch.setenv("R2_DELIVERY_READER_SECRET", "cloudflare-r2")
    monkeypatch.setenv("R2_DELIVERY_WRITER_SECRET", "cloudflare-r2")
    assert r2.config()["R2_DELIVERY_READER_SECRET"] == r2.config()["R2_DELIVERY_WRITER_SECRET"]
    monkeypatch.delenv("R2_DELIVERY_WRITER_SECRET")
    with pytest.raises(ValueError):
        r2.config()


@pytest.mark.parametrize("read,write", [("read", "write"), ("cloudflare-r2", "cloudflare-r2")])
def test_opt_in_registers_one_bounded_cpu_worker(monkeypatch, read, write):
    import modal
    monkeypatch.setenv("R2_DELIVERY_ENABLED", "1")
    monkeypatch.setenv("R2_DELIVERY_BUCKET", BUCKET)
    monkeypatch.setenv("R2_DELIVERY_ENDPOINT", ENDPOINT)
    monkeypatch.setenv("R2_DELIVERY_READER_SECRET", read)
    monkeypatch.setenv("R2_DELIVERY_WRITER_SECRET", write)
    app, image, source = MagicMock(), MagicMock(), MagicMock()
    app.name = "modal-vllm-sglang-tasks"
    monkeypatch.setattr(modal.Volume, "from_name", MagicMock(return_value=source))
    monkeypatch.setattr(modal.Secret, "from_name", MagicMock(side_effect=lambda name, **kw: name))
    options = r2.deployment_options(app, image)
    assert options["secrets"] == [read]
    app.function.assert_called_once()
    args = app.function.call_args.kwargs
    assert args["cpu"] == .5 and args["min_containers"] == 0
    assert args["max_containers"] == 1 and args["timeout"] == 600
    assert args["secrets"] == [write] and "gpu" not in args
    source.with_mount_options.assert_called_once_with(read_only=True, sub_path="/inference")


def test_expired_lease_only_explicit_request_can_renew():
    registry, store, spawn = Registry(), MagicMock(), MagicMock()
    now = [1000]
    delivery = r2.R2Delivery(registry, store, spawn, endpoint=ENDPOINT, bucket=BUCKET,
                             clock=lambda: now[0])
    assert delivery.request(TASK, ART) == "queued"
    now[0] = 1801  # new slot, previous reservation is still live
    assert delivery.request(TASK, ART) == "queued"
    assert spawn.call_count == 1
    now[0] = 1901
    assert delivery.ready_url(ART) is None
    assert spawn.call_count == 1
    assert delivery.request(TASK, ART) == "queued"
    assert spawn.call_count == 2
