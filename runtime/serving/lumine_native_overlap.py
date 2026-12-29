"""Bounded, opt-in acceptance instrumentation; no new route or replacement lock.

A real native request reaches its predecode hook *after* acquiring the native
slot. Then an internal same-owner ASGI request exercises the same native
endpoint while A owns the real lock. The second request is never executed if
the native slot is not held. No public untrusted entrypoint is added.
"""
import asyncio
from contextvars import ContextVar
import json
import time

REQUEST_ID = b"synthetic-overlap-a"
SECOND_ID = b"synthetic-overlap-b-internal"
PROOF_HEADER = b"x-evaluation-native-overlap"
MAX_BODY = 2 * 1024 * 1024


class OverlapProbe:
    def __init__(self, server):
        self.server = server
        self.ctx = ContextVar("native_overlap_context", default=None)
        self.used = False
        self.original = server._predecode_user_image_maybe_async

    def install(self):
        self.server._predecode_user_image_maybe_async = self.predecode
        self.server.app.add_middleware(self.middleware)

    def middleware(self, app):
        async def wrapped(scope, receive, send):
            headers = scope.get("headers", ())
            eligible = (
                not self.used and scope["type"] == "http"
                and scope.get("method") == "POST"
                and scope.get("path") == "/v1/chat/completions"
                and [v for k, v in headers if k.lower() == b"x-evaluation-request-id"]
                == [REQUEST_ID]
            )
            context = {"scope": scope, "body": bytearray(), "proof": None} if eligible else None
            token = self.ctx.set(context)
            if eligible:
                self.used = True
            async def capture():
                msg = await receive()
                if context is not None and msg["type"] == "http.request":
                    part = msg.get("body", b"")
                    if len(context["body"]) + len(part) > MAX_BODY:
                        context["oversized"] = True
                    elif not context.get("oversized"):
                        context["body"].extend(part)
                return msg
            async def receipt(msg):
                if context is not None and context.get("proof") is not None and msg["type"] == "http.response.start":
                    hdr = list(msg.get("headers", ()))
                    hdr.append((PROOF_HEADER, json.dumps(context["proof"], separators=(",", ":")).encode()))
                    msg = {**msg, "headers": hdr}
                await send(msg)
            try:
                await app(scope, capture, receipt)
            finally:
                self.ctx.reset(token)
        return wrapped

    async def predecode(self, *args, **kwargs):
        context = self.ctx.get()
        if context is not None and context["proof"] is None:
            # The real native route acquired this exact lock before invoking us.
            slot = self.server._request_slot_lock
            proof = {"first": REQUEST_ID.decode(), "second": SECOND_ID.decode(),
                     "held_before": slot.locked(), "start_ns": time.monotonic_ns()}
            context["proof"] = proof
            if proof["held_before"] and not context.get("oversized"):
                try:
                    status, detail = await asyncio.wait_for(self.second(context), timeout=3)
                    proof.update(status=status, detail=detail)
                except Exception as exc:
                    proof["error"] = type(exc).__name__
            proof.update(held_after=slot.locked(), end_ns=time.monotonic_ns())
            proof["ok"] = (proof["held_before"] and proof["held_after"]
                           and proof.get("status") == 409
                           and proof.get("detail") == "Model inference slot is busy")
            print(json.dumps({"event":"native_overlap_probe", **proof}), flush=True)
        # Do not modify the native lock, release semantics, or engine output.
        return await self.original(*args, **kwargs)

    async def second(self, context):
        scope = dict(context["scope"])
        # Keep only the same authenticated owner, not its proxy authorization or
        # external transport state. The actual guard and native route run again.
        scope["headers"] = [(k, v) for k, v in scope["headers"]
                            if k.lower() in (b"x-modal-server-session-id", b"content-type")]
        scope["headers"].append((b"x-evaluation-request-id", SECOND_ID))
        scope["state"] = {}
        sent = False
        status = None
        body = bytearray()
        async def receive():
            nonlocal sent
            if not sent:
                sent = True
                return {"type":"http.request", "body":bytes(context["body"]), "more_body":False}
            return {"type":"http.disconnect"}
        async def send(msg):
            nonlocal status
            if msg["type"] == "http.response.start":
                status = msg["status"]
            elif msg["type"] == "http.response.body":
                body.extend(msg.get("body", b""))
        await self.server.app(scope, receive, send)
        try:
            detail = json.loads(body).get("detail")
        except (ValueError, AttributeError):
            detail = None
        return status, detail
