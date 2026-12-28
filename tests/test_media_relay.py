import asyncio
import pytest
from runtime.utils.volume_download import _race, _relay_token


def test_scope(monkeypatch):
    monkeypatch.setenv("MODAL_MEDIA_TRANSPORT", "auto")
    token = "b" * 330
    url = "https://clobber.modal-storage.com/2/block/" + token
    path = "/inference/model-results/pika/example.mp4"
    assert _relay_token(url, path, "video") == token.encode()
    for bad in [url + "?extra", url.replace(".com", ".com.example"), url.replace("https:", "http:")]:
        assert _relay_token(bad, path, "video") is None
    assert _relay_token(url, "/inference/models/weights", "image") is None
    monkeypatch.setenv("MODAL_MEDIA_TRANSPORT", "direct")
    assert _relay_token(url, path, "image") is None


def test_race():
    stopped = []
    async def good():
        return b"verified"
    async def bad():
        raise ValueError("Invalid digest")
    async def slow():
        try:
            await asyncio.sleep(10)
        finally:
            stopped.append(True)
    assert asyncio.run(_race(good, bad)) == b"verified"
    assert asyncio.run(_race(bad, good)) == b"verified"
    assert asyncio.run(_race(slow, good, 0.01)) == b"verified"
    assert stopped
    with pytest.raises(OSError):
        asyncio.run(_race(bad, bad))


def test_profile_expiry_and_bounds(monkeypatch, tmp_path):
    from runtime.utils import volume_download as v
    monkeypatch.setattr(v, "PROFILE", tmp_path)
    assert v._policy("video") == (8, False)
    path = tmp_path / "routes-video.json"
    v.atomic_json(path, {"time": v.time.time(), "width": 2, "route": "direct"})
    assert v._policy("video") == (2, True)
    v.atomic_json(path, {"time": v.time.time() - 1801, "width": 2, "route": "direct"})
    assert v._policy("video") == (8, False)
    path.write_text("{bad")
    assert v._policy("video") == (8, False)
    assert [v._width(n, 5, False) for n in (1, 2, 4, 8, 16)] == [2, 4, 8, 16, 16]
    assert v._width(8, 5, True) == 4
    assert v._width(1, 0.1, False) == 1


def test_cache_requires_local_key(monkeypatch, tmp_path):
    from runtime.utils import volume_download as v
    monkeypatch.setattr(v, "PROFILE", tmp_path)
    assert not v._cache_headers("f"*64, 0)
    path = tmp_path / "relay-cache.key"
    path.write_text("invalid")
    assert not v._cache_headers("f"*64, 0)
    path.write_text("a"*64)
    assert v._cache_headers("f"*64, 2)["X-Media-Block"] == "f"*64 + "-2"


def test_streaming_prevents_redundant_transfer():
    async def run():
        receiving = asyncio.Event()
        async def first():
            receiving.set()
            await asyncio.sleep(0.03)
            return "ok"
        async def backup():
            pytest.fail("unnecessary parallel download")
        return await _race(first, backup, 0.005, receiving)
    assert asyncio.run(run()) == "ok"


def test_cancelled_socket_does_not_block_verified_result():
    from runtime.utils.volume_download import _closing

    async def run():
        release = asyncio.Event()

        async def stalled():
            try:
                await asyncio.sleep(30)
            finally:
                await release.wait()
                raise OSError("late transport error")

        async def verified():
            return b"ok"

        try:
            assert await asyncio.wait_for(_race(stalled, verified, 0.01), 1) == b"ok"
            assert _closing
        finally:
            release.set()
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        assert not _closing
    asyncio.run(run())


def test_progress_discriminates_stalled_and_nearly_complete_blocks():
    async def run(fraction):
        receiving = asyncio.Event()

        async def primary():
            receiving.set()
            await asyncio.sleep(0.8)
            return "primary"

        async def backup():
            return "backup"

        return await _race(primary, backup, 0.01, receiving, lambda: fraction)

    assert asyncio.run(run(0.1)) == "backup"
    assert asyncio.run(run(0.9)) == "primary"
