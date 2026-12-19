"""Archive input staging uses only canonical native originals and existing CAS."""
import hashlib
import io
from contextlib import contextmanager
from unittest.mock import Mock

import pytest
from PIL import Image

from orchestration.studio_inputs import prepare_work_input
from runtime.archive.huggingface import public_url
from runtime.config.storage import volume_key

BUCKET = "example/public"
WORK = "099-archive--" + "a"*64


class Volume:
    def __init__(self):
        self.files = {}
        self.uploads = 0

    def read_file(self, key):
        if key not in self.files:
            raise FileNotFoundError(key)
        yield self.files[key]

    @contextmanager
    def batch_upload(self, force=False):
        assert not force
        def put(stream, key):
            assert key not in self.files
            self.files[key] = stream.read()
            self.uploads += 1
        yield type("Batch", (), {"put_file": staticmethod(put)})()


class Response(io.BytesIO):
    status = 200


def fixture():
    buffer = io.BytesIO()
    Image.new("RGB", (16,16), "red").save(buffer, "PNG")
    blob = buffer.getvalue()
    asset = {"id": WORK+"/image/001", "name":"image.png", "kind":"image",
             "url":public_url(BUCKET, "works/"+WORK+"/001/image.png"),
             "thumb":"https://example.invalid/preview.webp", "bytes":len(blob)}
    return blob, asset


def test_cross_device_original_cached_without_local_receipt():
    blob, asset = fixture()
    vol, opener = Volume(), Mock(side_effect=lambda *a, **k: Response(blob))
    result = prepare_work_input(BUCKET,WORK,asset,"image",vol,opener=opener)
    digest = hashlib.sha256(blob).hexdigest()
    assert result == {"source":"hf","artifact":{"path":"workflow-inputs/preview-originals/"+digest,"sha256":digest,"size":len(blob)}}
    assert opener.call_args.args[0].full_url == asset["url"]
    assert vol.files[volume_key("/"+result["artifact"]["path"])] == blob
    assert prepare_work_input(BUCKET,WORK,asset,"first_frame",vol,opener=opener) == result
    assert vol.uploads == 1


def test_known_original_reuses_verified_volume_and_restores_from_native_hf():
    blob, asset = fixture()
    ref = {"path":"model-results/ming/old/image.png","sha256":hashlib.sha256(blob).hexdigest(),"size":len(blob)}
    asset["artifact"] = ref
    vol, opener = Volume(), Mock(side_effect=lambda *a, **k: Response(blob))
    vol.files[volume_key("/"+ref["path"])] = blob
    assert prepare_work_input(BUCKET,WORK,asset,"image",vol,opener=opener) == {"source":"modal","artifact":ref}
    opener.assert_not_called()
    vol.files.clear()
    result = prepare_work_input(BUCKET,WORK,asset,"first_frame",vol,opener=opener)
    assert result["source"] == "hf" and result["artifact"]["sha256"] == ref["sha256"]
    assert opener.call_args.args[0].full_url == asset["url"]
    assert vol.uploads == 1


@pytest.mark.parametrize("changes,field", [
    ({"url":"https://example.invalid/evil.png"},"image"),
    ({"name":"image.preview.webp"},"image"),
    ({"id":"another-work/image/001"},"image"),
    ({"kind":"video"},"image"),
    ({"bytes":20*1024*1024+1},"first_frame"),
    ({"bytes":64*1024*1024+1},"image"),
    ({},"invalid"),
])
def test_invalid_asset_does_not_read_or_write(changes,field):
    _, asset = fixture()
    vol, opener = Volume(), Mock(side_effect=AssertionError("network forbidden"))
    with pytest.raises(ValueError):
        prepare_work_input(BUCKET,WORK,{**asset,**changes},field,vol,opener=opener)
    opener.assert_not_called()
    assert not vol.files


@pytest.mark.parametrize("mode", ["short","long","corrupt"])
def test_bad_remote_content_never_staged(mode):
    blob, asset = fixture()
    if mode == "short":
        data = blob[:-1]
    elif mode == "long":
        data = blob+b"x"
    else:
        data = b"\x89PNG\r\n\x1a\n" + b"x"*(len(blob)-8)
    vol, opener = Volume(), Mock(side_effect=lambda *a, **k: Response(data))
    with pytest.raises(ValueError):
        prepare_work_input(BUCKET,WORK,asset,"image",vol,opener=opener)
    assert not vol.files
