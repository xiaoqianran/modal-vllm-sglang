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
