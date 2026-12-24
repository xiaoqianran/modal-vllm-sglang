import io
import json
import tarfile
from pathlib import Path
from unittest.mock import patch

import pytest

from runtime.serving import compiler_cache as c
from runtime.tasks.task_identity import intent_digest
from runtime.utils.files import atomic_json, sha256_file


def test_immutable_roundtrip_and_no_repeat_publish(tmp_path):
    identity = {"model": "relay", "gpu": "L40S", "arch": [8, 9], "shape": [720, 1280, 16]}
    base, store = tmp_path/"local", tmp_path/"remote"
    with c.compiler_workspace(identity, base=base, store=store) as (env, finish):
        root = Path(env["TORCHINDUCTOR_CACHE_DIR"])
        root.mkdir()
        (root/"test.so").write_bytes(b"compiled fixture")
        (root/"test.lock").touch()
        assert env["TORCHINDUCTOR_FX_GRAPH_CACHE"] == "1"
        finish()
    key = intent_digest(identity)
    assert not (base/key).exists()
    entry = store/key
    [manifest] = list(entry.glob("*.json"))
    [archive] = list(entry.glob("*.tar"))
    value = json.loads(manifest.read_text())
    assert value["file_count"] == 1 and sha256_file(archive) == value["archive_sha256"]
    with patch.object(c, "publish", side_effect=AssertionError("must not republish")):
        with c.compiler_workspace(identity, base=base, store=store) as (env, finish):
            root = Path(env["TORCHINDUCTOR_CACHE_DIR"])
            assert (root/"test.so").read_bytes() == b"compiled fixture"
            finish()
    other = {**identity, "shape": [720, 1280, 32]}
    with c.compiler_workspace(other, base=base, store=store) as (env, _):
        assert not Path(env["TORCHINDUCTOR_CACHE_DIR"]).exists()


@pytest.mark.parametrize("damage", ["sha", "missing", "identity", "malformed"])
def test_corruption_fallback_never_partial(tmp_path, damage):
    identity, base, store = {"id": 1}, tmp_path/"local", tmp_path/"store"
    with c.compiler_workspace(identity, base=base, store=store) as (env, finish):
        folder = Path(env["TRITON_CACHE_DIR"])
        folder.mkdir()
        (folder/"kernel").write_bytes(b"compiled")
        finish()
    [manifest] = list((store/intent_digest(identity)).glob("*.json"))
    archive = manifest.with_suffix(".tar")
    if damage == "sha":
        archive.write_bytes(b"bad")
    elif damage == "missing":
        manifest.unlink()
    elif damage == "identity":
        value = json.loads(manifest.read_text())
        atomic_json(manifest, {**value, "identity": {"id": 2}})
    else:
        atomic_json(manifest, [])
    with c.compiler_workspace(identity, base=base, store=store) as (env, _):
        assert not Path(env["TRITON_CACHE_DIR"]).exists()


@pytest.mark.parametrize("name,kind", [("../escape", "file"), ("triton/link", "link"), ("triton/../escape", "file")])
def test_archive_with_valid_sha_but_unsafe_entry_is_rejected(tmp_path,name,kind):
    identity = {"id": 1}
    entry = tmp_path/"store"/intent_digest(identity)
    entry.mkdir(parents=True)
    tarpath = entry/"seed.tar"
    with tarfile.open(tarpath,"w:") as tar:
        safe = tarfile.TarInfo("triton/good"); safe.size=1
        tar.addfile(safe,io.BytesIO(b"x"))
        member=tarfile.TarInfo(name); member.size=1
        if kind=="link":
            member.type=tarfile.SYMTYPE;member.linkname="/etc/passwd";member.size=0
            tar.addfile(member)
        else:
            tar.addfile(member,io.BytesIO(b"x"))
    digest=sha256_file(tarpath)
    archive=entry/(digest+".tar");tarpath.rename(archive)
    atomic_json(entry/(digest+".json"),{"version":1,"identity":identity,"archive_sha256":digest,
          "archive_bytes":archive.stat().st_size,"file_count":2,"payload_bytes":2})
    with c.compiler_workspace(identity,base=tmp_path/"local",store=tmp_path/"store") as (env,_):
        assert not Path(env["TRITON_CACHE_DIR"]).exists()
        assert not (tmp_path/"escape").exists()


def test_nonpersistent_mode_and_failed_generation_do_not_publish(tmp_path):
    base, store = tmp_path/"local", tmp_path/"store"
    with c.compiler_workspace(None,base=base,store=store) as (env,finish):
        folder=Path(env["CUDA_CACHE_PATH"]);folder.mkdir()
        (folder/"kernel").write_bytes(b"temp")
        finish()
    assert not store.exists()
    with pytest.raises(RuntimeError):
        with c.compiler_workspace({"id":1},base=base,store=store) as (env,_):
            folder=Path(env["CUDA_CACHE_PATH"]);folder.mkdir()
            (folder/"kernel").write_bytes(b"temp")
            raise RuntimeError("failed inference")
    assert not store.exists()
