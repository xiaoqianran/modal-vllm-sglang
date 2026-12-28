"""Offline delivery regression for the real standalone Modal entrypoints."""
import json
import runpy
from contextlib import nullcontext
from pathlib import Path, PurePosixPath
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from runtime.utils.sr_outputs import collect_sr_outputs

ROOT = Path(__file__).resolve().parents[1]
VIDEO = bytes(4) + b"ftyp" + bytes(56)  # container header fixture, not a playable clip
LOG = b"worker log\n"
KEY = "inference/test/run/output.mp4"


@pytest.mark.parametrize(("folder", "suffix"), [
    ("video-enhance-001-seedvr2-7b-bf16-l40s", ".tela.log"),
    ("video-enhance-002-lightx2v-relayvsr-x2-l40s", ".lightx2v.log"),
    ("video-enhance-003-flashvsr-plus-turbo-l40s", ".flashvsr.log"),
])
def test_standalone_entrypoint_delivers_complete_files(tmp_path, folder, suffix):
    import modal

    source, target = tmp_path / "input.mp4", tmp_path / "result.mp4"
    source.write_bytes(b"input fixture")
    uploads, reads = [], []
    receipt = {}

    def upscale(input_key, output_key, *_):
        assert uploads == [(str(source.resolve()), input_key)]
        receipt.update(output_key=output_key, log_key=str(PurePosixPath(output_key).with_suffix(suffix)),
                       output_bytes=len(VIDEO))
        return receipt

    def read(key):
        reads.append(key)
        return iter({receipt["output_key"]: (VIDEO[:25], VIDEO[25:]), receipt["log_key"]: (LOG,)}[key])

    volume = SimpleNamespace(batch_upload=lambda: nullcontext(SimpleNamespace(
        put_file=lambda path, key: uploads.append((path, key)))), read_file=read)
    main = runpy.run_path(str(ROOT / "models" / folder / "app.py"))["main"]
    with patch.object(modal.Volume, "from_name", return_value=volume), patch.dict(main.info.raw_f.__globals__, {
        "prepare_weights": SimpleNamespace(remote=lambda: {"cached": True}),
        "upscale_video": SimpleNamespace(remote=upscale),
    }):
        main(str(source), str(target))
    assert reads == [receipt["output_key"], receipt["log_key"]]
    assert target.read_bytes() == VIDEO
    assert target.with_suffix(suffix).read_bytes() == LOG
    assert json.loads(target.with_suffix(".metrics.json").read_text(encoding="utf-8")) == receipt


@pytest.mark.parametrize("failure", ["video interruption", "short", "long", "invalid mp4", "log interruption",
                                     "wrong output key", "wrong log key", "missing size"])
def test_failed_transfer_preserves_all_previous_files(tmp_path, failure):
    target = tmp_path / "result.mp4"
    suffix = ".tela.log"
    previous = {target: b"old video", target.with_suffix(suffix): b"old log",
                target.with_suffix(".metrics.json"): b"old metrics"}
    for path, data in previous.items():
        path.write_bytes(data)
    log_key = str(PurePosixPath(KEY).with_suffix(suffix))
    result = dict(output_key=KEY, log_key=log_key, output_bytes=len(VIDEO))
    if failure == "wrong output key":
        result["output_key"] = "different.mp4"
    if failure == "wrong log key":
        result["log_key"] = "different.log"
    if failure == "missing size":
        del result["output_bytes"]

    def read(key):
        if key == KEY:
            yield {"short": VIDEO[:-1], "long": VIDEO + b"x", "invalid mp4": bytes(len(VIDEO))}.get(failure, VIDEO)
            if failure == "video interruption":
                raise OSError("transfer stopped")
        else:
            assert key == log_key
            yield LOG
            if failure == "log interruption":
                raise OSError("log stopped")

    with pytest.raises((ValueError, OSError)):
        collect_sr_outputs(SimpleNamespace(read_file=read), KEY, target, result, suffix, overwrite=True)
    assert {p: p.read_bytes() for p in tmp_path.iterdir()} == previous


@pytest.mark.parametrize(("folder", "suffix"), [
    ("video-enhance-001-seedvr2-7b-bf16-l40s", ".tela.log"),
    ("video-enhance-002-lightx2v-relayvsr-x2-l40s", ".lightx2v.log"),
    ("video-enhance-003-flashvsr-plus-turbo-l40s", ".flashvsr.log"),
])
def test_output_collisions_fail_before_any_cloud_call(tmp_path, folder, suffix):
    import modal
    source, target = tmp_path / "original.mp4", tmp_path / "output.mp4"
    source.write_bytes(b"original")
    main = runpy.run_path(str(ROOT / "models" / folder / "app.py"))["main"]
    with patch.object(modal.Volume, "from_name") as lookup:
        for overwrite in (False, True):
            with pytest.raises(ValueError, match="Input cannot be an output"):
                main(str(source), str(source), overwrite=overwrite)
        for occupied in (target, target.with_suffix(suffix), target.with_suffix(".metrics.json")):
            occupied.write_bytes(b"existing")
            with pytest.raises(FileExistsError):
                main(str(source), str(target))
            assert occupied.read_bytes() == b"existing"
            occupied.unlink()
        lookup.assert_not_called()
    assert source.read_bytes() == b"original"


def test_output_created_during_transfer_is_never_overwritten(tmp_path):
    target, suffix = tmp_path / "result.mp4", ".tela.log"
    log_key = str(PurePosixPath(KEY).with_suffix(suffix))
    def read(key):
        if key == KEY:
            yield VIDEO
        else:
            target.write_bytes(b"another finished run")
            yield LOG
    with pytest.raises(FileExistsError):
        collect_sr_outputs(SimpleNamespace(read_file=read), KEY, target,
                           dict(output_key=KEY, log_key=log_key, output_bytes=len(VIDEO)), suffix)
    assert target.read_bytes() == b"another finished run"
    assert set(tmp_path.iterdir()) == {target}
