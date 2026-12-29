import asyncio
import time
from runtime.utils.files import atomic_json
import pytest
from modal_benchmark.transfer._blocks import _race, _width
from runtime.utils.volume_download import _relay_token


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
    assert v.project_policy().history("video") == (8, False)
    path = tmp_path / "routes-video.json"
    atomic_json(path, {"time": time.time(), "width": 2, "route": "direct"})
    assert v.project_policy().history("video") == (2, True)
    atomic_json(path, {"time": time.time() - 1801, "width": 2, "route": "direct"})
    assert v.project_policy().history("video") == (8, False)
    path.write_text("{bad")
    assert v.project_policy().history("video") == (8, False)
    assert [_width(n, 5, False) for n in (1, 2, 4, 8, 16)] == [2, 4, 8, 16, 16]
    assert _width(8, 5, True) == 4
    assert _width(1, 0.1, False) == 1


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
    from modal_benchmark.transfer._blocks import _closing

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


def test_range_tail_checks_bounds_order_and_digest():
    import hashlib
    from modal_benchmark.transfer._blocks import _range_tail

    data = b"0123456789"
    digest = hashlib.sha256(data).digest()
    calls = []

    async def read(start, end):
        calls.append((start, end))
        if start == 3:
            await asyncio.sleep(0.01)
        return 206, f"bytes {start}-{end}/10", data[start:end+1]

    assert asyncio.run(_range_tail(data[:3], 10, digest, read, 3)) == data
    assert calls == [(3, 5), (6, 8), (9, 9)]
    with pytest.raises(ValueError, match="checksum"):
        asyncio.run(_range_tail(b"bad", 10, digest, read, 3))


@pytest.mark.parametrize("response", [
    (200, "bytes 2-3/4", b"cd"),
    (206, "bytes 0-1/4", b"cd"),
    (206, "bytes 2-3/4", b"c"),
    (409, None, b""),
])
def test_reject_invalid_ranges(response):
    from modal_benchmark.transfer._blocks import _range_tail

    async def read(start, end):
        return response

    with pytest.raises(ValueError, match="Invalid R2 range"):
        asyncio.run(_range_tail(b"ab", 4, b"digest", read))


def test_scheduler_refills_before_slow_first_block(tmp_path):
    import hashlib
    from modal_benchmark.transfer._blocks import _recover_blocks

    async def run():
        third = asyncio.Event()
        data = b"abcdef"
        active = 0

        async def fetch(i, pos, size):
            nonlocal active
            active += 1
            assert active <= 2
            if i == 0:
                await asyncio.wait_for(third.wait(), 2)
            if i == 2:
                third.set()
            active -= 1
            return data[pos:pos+size]

        target = tmp_path / "media"
        await _recover_blocks(target, {"sha256": hashlib.sha256(data).hexdigest()},
                              len(data), [1]*len(data), fetch, concurrency=2)
        assert target.read_bytes() == data

    asyncio.run(run())


def test_range_tail_propagates_missing_slice():
    from modal_benchmark.transfer._blocks import _range_tail

    async def missing(start, end):
        raise TimeoutError("missing slice")

    with pytest.raises(TimeoutError):
        asyncio.run(_range_tail(b"x", 8, b"digest", missing, 2))


def test_empty_prefix_full_range_and_single_byte_tail():
    import hashlib
    from modal_benchmark.transfer._blocks import _range_tail
    data = b"abcdefg"

    async def read(start, end):
        return 206, f"bytes {start}-{end}/7", data[start:end+1]

    for prefix in (b"", data[:-1]):
        assert asyncio.run(_range_tail(prefix, len(data), hashlib.sha256(data).digest(), read, 3)) == data


def test_native_relay_requires_local_opt_in(monkeypatch, tmp_path):
    from runtime.utils import volume_download as v
    monkeypatch.setattr(v, "PROFILE", tmp_path)
    sdk = object()
    assert v.project_policy().session(sdk, None) is sdk


def test_relay_probe_prefers_reachable_family_and_never_sends_credentials(monkeypatch):
    from runtime.utils import volume_download as v
    policy = v.project_policy()
    monkeypatch.setattr(policy, "preferred", False)
    monkeypatch.setattr(policy, "probed_at", 0.0)

    class Response:
        status = 200

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        async def read(self):
            return b""

    class Pool:
        def __init__(self, ipv6):
            self.ipv6 = ipv6

        def get(self, url, **kwargs):
            assert url == "https://modal-media.202820.xyz/cdn-cgi/trace"
            assert kwargs == {"allow_redirects": False, "timeout": 2}
            if not self.ipv6:
                raise OSError("unavailable")
            return Response()

    monkeypatch.setattr(policy, "session", lambda sdk, adapter, ipv6: Pool(ipv6))
    asyncio.run(policy.prime(None, None))
    assert policy.preferred is True
