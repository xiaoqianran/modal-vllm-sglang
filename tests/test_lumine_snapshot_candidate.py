"""Offline snapshot gate/source registration tests, no remote GPU."""
import inspect
from pathlib import Path
import runpy
import threading
from types import SimpleNamespace
from unittest.mock import MagicMock,patch
import modal
import pytest

from runtime.serving.lumine_snapshot_gate import assert_pristine
from runtime.serving import lumine_snapshot_candidate as candidate

ROOT=Path(__file__).resolve().parents[1]
WHEELS=ROOT/"models/language-005-lumine2-sash-wheels/model.json"
SCRIPT=ROOT/"models/language-005-lumine2-sash/snapshot_candidate.py"


def fixture_native():
    return SimpleNamespace(
        _state=SimpleNamespace(total_turns=0, episode_turns=0, last_request_ts=0,
             history=[], pending_compact_fn=None, system_prompt=None, context_initialized=False),
        _executor=SimpleNamespace(kv_seq=SimpleNamespace(item=lambda:0)),
        _request_slot_lock=threading.Lock(), _inference_lock=threading.RLock(),
        _context_compact_pool=SimpleNamespace(_threads=set()))


def test_checkpoint_rejects_session_and_lock_state():
    server=fixture_native()
    assert_pristine(server)
    server._state.total_turns=1
    with pytest.raises(RuntimeError,match="request state"):
        assert_pristine(server)
    server=fixture_native()
    with server._request_slot_lock:
        with pytest.raises(RuntimeError,match="request lock"):
            assert_pristine(server)
    with server._inference_lock:
        with pytest.raises(RuntimeError,match="inference lock"):
            assert_pristine(server)
    server._context_compact_pool._threads=[SimpleNamespace(is_alive=lambda:True)]
    with pytest.raises(RuntimeError,match="compaction thread"):
        assert_pristine(server)


def test_sdk_snapshot_registration_and_explicit_opt_in(monkeypatch):
    monkeypatch.delenv("LUMINE_GPU_SNAPSHOT_EXPERIMENT",raising=False)
    with pytest.raises(RuntimeError,match="explicitly opt in"):
        runpy.run_path(str(SCRIPT))
    monkeypatch.setenv("LUMINE_GPU_SNAPSHOT_EXPERIMENT","1")
    result=runpy.run_path(str(SCRIPT))
    assert isinstance(result["app"],modal.App)
    assert isinstance(result["SnapshotSash"],modal.Server)
    monkeypatch.setattr(modal,"is_local",lambda:False)
    assert "app" not in runpy.run_path(str(SCRIPT))
    assert inspect.isclass(candidate.SnapshotSash)


def test_snapshot_recipe_single_private_server():
    image=MagicMock()
    image.add_local_file.return_value=image
    vol=MagicMock()
    app=MagicMock()
    app.server.return_value=lambda cls:cls
    with patch.object(candidate.modal,"App",return_value=app), \
         patch.object(candidate.modal.Volume,"from_name",return_value=vol), \
         patch.object(candidate,"build_image",return_value=image):
        candidate.create_snapshot_candidate(WHEELS)
    args=app.server.call_args.kwargs
    assert args["enable_memory_snapshot"] and args["experimental_options"]=={"enable_gpu_snapshot":True}
    assert args["min_containers"]==0 and args["max_containers"]==1
    assert args["target_concurrency"]==1 and args["max_concurrency"]==1
    assert not args["unauthenticated"] and args["restrict_modal_access"]
    assert vol.with_mount_options.call_args.kwargs["read_only"] is True
