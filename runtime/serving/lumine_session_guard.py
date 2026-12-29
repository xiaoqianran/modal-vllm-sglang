"""Experimental single-owner gate for Lumine's native ASGI application.

Use only behind an authenticated Modal Sessioned Server. The proxy injects
the session ID; this module does not authenticate arbitrary network clients.
Once a native process has seen an owner, it refuses all other session IDs for
its entire lifetime. Native /reset never releases that ownership.
"""
import json
import re
import threading

SESSION_HEADER = b"x-modal-server-session-id"
SESSION_ID = re.compile(rb"sd-[A-Za-z0-9_-]{1,128}\Z")
ROUTES = {
    ("GET", "/health"),
    ("POST", "/reset"),
    ("POST", "/v1/chat/completions"),
}


class ExclusiveSessionGuard:
    """Pure ASGI middleware; preserves native response streaming and 409 guard."""

    def __init__(self, app):
        self.app = app
        self.owner = None
        self.lock = threading.Lock()

    async def __call__(self, scope, receive, send):
        if scope["type"] == "lifespan":
            return await self.app(scope, receive, send)
        if scope["type"] == "websocket":
            await send({"type": "websocket.close", "code": 1008})
            return
        if scope["type"] != "http":
            raise ValueError("Unsupported ASGI scope")
        if (scope.get("method"), scope.get("path")) not in ROUTES:
            return await self._deny(send, 404, "Unsupported route")
        values = [
            value for key, value in scope.get("headers", ())
            if key.lower() == SESSION_HEADER
        ]
        # Duplicate client-supplied/routing headers are ambiguous: fail closed.
        if len(values) != 1 or SESSION_ID.fullmatch(values[0]) is None:
            return await self._deny(send, 403, "Validated Modal session required")
        with self.lock:
            if self.owner is None:
                self.owner = values[0]
            allowed = self.owner == values[0]
        if not allowed:
            return await self._deny(send, 409, "Container already belongs to another session")
        # Never reset or switch ownership here, even after an idle reset.
        await self.app(scope, receive, send)

    @staticmethod
    async def _deny(send, status, detail):
        body = json.dumps({"detail": detail}).encode("utf-8")
        await send({"type": "http.response.start", "status": status, "headers": [
            (b"content-type", b"application/json"),
            (b"cache-control", b"no-store"),
        ]})
        await send({"type": "http.response.body", "body": body})


def main():
    # Use the exact pinned SASH startup, state machine, kernels and ASGI app.
    # No forward proxy, custom model logic or multiprocess workers.
    from sash import server

    import os
    if os.environ.get("LUMINE_NATIVE_OVERLAP_PROBE") == "1":
        from runtime.serving.lumine_native_overlap import OverlapProbe
        OverlapProbe(server).install()
    server.app.add_middleware(ExclusiveSessionGuard)
    server.main()


if __name__ == "__main__":
    main()
