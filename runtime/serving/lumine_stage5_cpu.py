"""CPU-only isolated preparation and Function queue fixture."""
from pathlib import Path
import hashlib
import json
import time


def prep():
    import inspect
    from runtime.config.model_cache import verify_cache
    from runtime.config.model_spec import validate
    from runtime.serving.lumine_session_candidate import SessionedSash, guarded_argv, WRAPPER_MODULE
    from runtime.serving.lumine_wheel_check import check_wheels
    spec = validate(json.loads(Path("/opt/model.json").read_text(encoding="utf-8")))
    paths, fp = verify_cache(spec, phase="sessioned_cpu_preflight")
    assert fp == "a931ddf75b301b2ca34896ce971403676a9e694c84f6dcc26e53731c3c7cf6da"
    assert inspect.isclass(SessionedSash)
    argv = guarded_argv(spec, paths)
    assert argv[4] == WRAPPER_MODULE
    result = check_wheels()
    assert all(d["native_import"] for d in result["extensions"].values())
    import ast
    source=Path('/opt/lumine2/server/sash/server.py').read_text(encoding='utf-8')
    tree=ast.parse(source)
    assert any(isinstance(node,ast.FunctionDef) and node.name=='main' for node in tree.body)
    from runtime.serving.lumine_native_overlap import OverlapProbe
    assert inspect.isclass(OverlapProbe)
    route=next(node for node in tree.body if isinstance(node,ast.AsyncFunctionDef) and node.name=='chat_completions')
    locks=[node.lineno for node in ast.walk(route) if isinstance(node,ast.Call) and ast.unparse(node.func)=='_request_slot_lock.acquire']
    predecodes=[node.lineno for node in ast.walk(route) if isinstance(node,ast.Call) and ast.unparse(node.func)=='_predecode_user_image_maybe_async']
    assert len(locks)==1 and predecodes and locks[0]<min(predecodes)
    result['native_overlap_hook_preflight']={'lock_line':locks[0],'predecode_lines':sorted(predecodes),'probe_import':True}
    # Full sash.server import intentionally initializes CUDA via engine._UNIT_SCALE.
    # CPU preflight validates import-safe native extension modules, not this GPU-only entry.
    result.update(cache_fingerprint=fp, raw_class=True, native_app_source_parse=True,
                  native_app_import='GPU-only: engine._UNIT_SCALE allocates CUDA tensor')
    return json.dumps(result)


def batch_task(index, delay):
    """Independent work; deterministic payload, not LLM inference."""
    time.sleep(delay)
    digest = hashlib.sha256(str(index).encode()).hexdigest()
    print(json.dumps({"event":"batch_done","index":index,"sha256":digest}),flush=True)
    return {"index":index,"sha256":digest}
