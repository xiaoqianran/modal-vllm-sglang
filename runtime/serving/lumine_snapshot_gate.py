"""Private two-pipe barrier between native initialization and HTTP listen.

The only permitted checkpoint is a pristine, fully warmed native model, with
the listener/owner middleware not yet started. No request or external token.
"""
import json
import os
import select
import subprocess
import time


class StartupGate:
    def __init__(self, argv, *, timeout):
        ready_r, ready_w = os.pipe()
        go_r, go_w = os.pipe()
        self.process = None
        self.go = None
        try:
            env = {**os.environ, "LUMINE_READY_FD": str(ready_w), "LUMINE_GO_FD": str(go_r)}
            self.process = subprocess.Popen(argv, env=env, pass_fds=(ready_w, go_r))
            self.go = go_w
            os.close(ready_w)
            ready_w = None
            os.close(go_r)
            go_r = None
            deadline = time.monotonic() + timeout
            payload = bytearray()
            while time.monotonic() < deadline:
                if self.process.poll() is not None:
                    raise RuntimeError("Native initialization process exited")
                readable, _, _ = select.select([ready_r], [], [], min(0.25, max(0, deadline-time.monotonic())))
                if readable:
                    part = os.read(ready_r, 4096)
                    if not part:
                        raise RuntimeError("Native readiness pipe closed")
                    payload.extend(part)
                    if len(payload) > 4096:
                        raise RuntimeError("Oversized native readiness")
                    if b"\n" in payload:
                        self.receipt = json.loads(payload)
                        if self.receipt.get("pristine") is not True:
                            raise RuntimeError("Native checkpoint is not pristine")
                        return
            raise TimeoutError("Native readiness barrier timed out")
        except BaseException:
            self.close()
            raise
        finally:
            os.close(ready_r)
            if ready_w is not None:
                os.close(ready_w)
            if go_r is not None:
                os.close(go_r)
            if self.go is None:
                try:
                    os.close(go_w)
                except OSError:
                    pass

    def release(self):
        if self.go is None or self.process.poll() is not None:
            raise RuntimeError("Native checkpoint barrier unavailable")
        try:
            if os.write(self.go, b"G") != 1:
                raise RuntimeError("Native resume pipe write failed")
        finally:
            os.close(self.go)
            self.go = None

    def close(self):
        from runtime.serving.process_lifecycle import stop_process
        if self.go is not None:
            os.close(self.go)
            self.go = None
        if self.process is not None:
            stop_process(self.process)


def child_wait(receipt):
    ready = int(os.environ.pop("LUMINE_READY_FD"))
    go = int(os.environ.pop("LUMINE_GO_FD"))
    try:
        raw = json.dumps(receipt, separators=(",", ":")).encode() + b"\n"
        if len(raw) > 4096 or os.write(ready, raw) != len(raw):
            raise RuntimeError("Failed to publish native readiness")
    finally:
        os.close(ready)
    try:
        if not select.select([go], [], [], 240)[0] or os.read(go, 1) != b"G":
            raise RuntimeError("Snapshot barrier cancelled")
    finally:
        os.close(go)


def assert_pristine(server):
    state = server._state
    if (state.total_turns or state.episode_turns or state.last_request_ts
            or state.history or state.pending_compact_fn is not None
            or state.system_prompt is not None or state.context_initialized
            or server._executor.kv_seq.item() != 0):
        raise RuntimeError("Native model has request state")
    if server._request_slot_lock.locked():
        raise RuntimeError("Native request lock held")
    lock = server._inference_lock
    if getattr(lock, "_is_owned", lambda: False)() or not lock.acquire(blocking=False):
        raise RuntimeError("Native inference lock held")
    lock.release()
    if any(t.is_alive() for t in server._context_compact_pool._threads):
        raise RuntimeError("Native compaction thread already started")
    if getattr(server._executor, "_tp2_coord", None) is not None:
        raise RuntimeError("Multi-GPU snapshot unsupported")


def main():
    from sash import server
    from runtime.serving.lumine_session_guard import ExclusiveSessionGuard
    from runtime.serving.lumine_native_overlap import OverlapProbe

    native_run = server.uvicorn.run
    def deferred_run(app, **kwargs):
        if app is not server.app:
            raise RuntimeError("Unexpected native HTTP application")
        server._cuda_sync()
        assert_pristine(server)
        receipt = {"pristine": True, "kv_seq": 0, "total_turns": 0,
                   "episode_turns": 0, "history": 0, "no_listener": True}
        print(json.dumps({"event":"snapshot_native_pristine", **receipt}), flush=True)
        child_wait(receipt)
        # Re-check and attach the brand-new guard after the checkpoint boundary.
        assert_pristine(server)
        server._cuda_sync()
        server._gpu_info = server._describe_gpu(server._executor.kv_seq.device)
        if os.environ.get("LUMINE_NATIVE_OVERLAP_PROBE") == "1":
            OverlapProbe(server).install()
        app.add_middleware(ExclusiveSessionGuard)
        print(json.dumps({"event":"snapshot_native_resume","fresh_owner_guard":True,
                          **receipt}), flush=True)
        return native_run(app, **kwargs)
    server.uvicorn.run = deferred_run
    try:
        server.main()
    finally:
        server.uvicorn.run = native_run


if __name__ == "__main__":
    main()
