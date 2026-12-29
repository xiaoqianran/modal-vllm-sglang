"""Explicit CPU-only Modal session boundary probe. Never deploys automatically."""
import os
from pathlib import Path
import threading
import uuid

import modal

class Probe:
    @modal.enter()
    def start(self):
        from fastapi import FastAPI, Request
        import uvicorn
        from session_guard import ExclusiveSessionGuard
        native = FastAPI()
        instance = uuid.uuid4().hex
        state = {"turns": 0}
        @native.get("/health")
        async def health(request: Request):
            return {"instance": instance, "turns": state["turns"],
                    "session": request.headers.get("x-modal-server-session-id")}
        @native.post("/v1/chat/completions")
        async def chat():
            state["turns"] += 1
            return {"turns": state["turns"]}
        @native.post("/reset")
        async def reset():
            state["turns"] = 0
            return {"ok": True}
        native.add_middleware(ExclusiveSessionGuard)
        self.http = uvicorn.Server(uvicorn.Config(native, host="0.0.0.0", port=8000,
                                                   access_log=False))
        self.thread = threading.Thread(target=self.http.run, daemon=True)
        self.thread.start()

    @modal.exit()
    def cleanup(self):
        self.http.should_exit = True
        self.thread.join(timeout=5)


# Cloud hydration imports only the class; local recipe paths/env are unavailable there.
if modal.is_local():
    APP_NAME = os.environ["LUMINE_CPU_PROBE_APP"]
    if not APP_NAME.startswith("lumine-session-cpu-probe-"):
        raise RuntimeError("Require unique probe App")
    app = modal.App(APP_NAME)
    root = Path(__file__).resolve().parents[1]
    image = (modal.Image.debian_slim(python_version="3.12")
             .uv_pip_install("fastapi==0.115.14", "uvicorn==0.34.3")
             .add_local_file(str(root / "runtime/serving/lumine_session_guard.py"),
                             "/root/session_guard.py", copy=False))
    Probe = app.server(image=image, cpu=0.125, memory=256, port=8000,
                       startup_timeout=60, min_containers=0, max_containers=1,
                       buffer_containers=0, scaledown_window=5, max_concurrency=1,
                       target_concurrency=1, unauthenticated=False,
                       restrict_modal_access=True, enable_memory_snapshot=False)(modal.sessioned()(Probe))
