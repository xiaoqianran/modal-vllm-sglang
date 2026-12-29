"""Run real CPU session tests against a deployed unique probe, no secret logs."""
import asyncio
import httpx
import json
import os
from pathlib import Path
from urllib.parse import urlsplit

import modal


def request(url, route, *, method="GET", token=None, extra=()):
    parts = urlsplit(url)
    if parts.scheme != "https":
        raise ValueError("Refuse non-HTTPS endpoint")
    headers = list(extra)
    if token:
        headers.insert(0, ("Modal-Authorization", "Bearer " + token))
    with httpx.Client(timeout=8, trust_env=True, follow_redirects=False) as client:
        response = client.request(method, url.rstrip("/") + route, headers=headers)
        try:
            body = response.json()
        except ValueError:
            body = {}
        return response.status_code, body


async def main():
    name = os.environ["LUMINE_CPU_PROBE_APP"]
    if not name.startswith("lumine-session-cpu-probe-"):
        raise ValueError("Require unique probe App")
    server = modal.Server.from_name(name, "Probe", environment_name="main")
    report = {"app": name, "sdk": modal.__version__, "checks": [], "ok": False}
    tokens = []
    def check(label, ok, **details):
        report["checks"].append({"label": label, "ok": bool(ok), **details})
        if not ok:
            raise AssertionError(label)
    try:
        url = await asyncio.wait_for(server.get_url.aio(), timeout=30)
        status, _ = request(url, "/health")
        check("no_token_rejected", status in (401, 403), status=status)
        a = await asyncio.wait_for(server.sessions.start.aio(idle_timeout=60), timeout=60)
        tokens.append(a.token)
        status, body = request(url, "/health", token=a.token,
                               extra=[("X-Modal-Server-Session-Id", "sd-forged")])
        check("first_spoof_rejected_or_overwritten",
              status in (403, 409) or status == 200 and body.get("session") == a.session_id,
              status=status, injected_matches=body.get("session")==a.session_id)
        status, body = request(url, "/health", token=a.token)
        check("honest_a", status == 200 and body.get("session") == a.session_id
              and body.get("turns") == 0, status=status)
        instance = body["instance"]
        status, body = request(url, "/health", token=a.token,
                               extra=[("X-Modal-Server-Session-Id","sd-a"),
                                      ("X-Modal-Server-Session-Id","sd-b")])
        check("duplicate_spoof_rejected_or_overwritten",
              status in (400, 403, 409) or status == 200 and body.get("session") == a.session_id,
              status=status)
        status, _ = request(url, "/health", extra=[("X-Modal-Server-Session-Id","sd-forged")])
        check("header_alone_rejected", status in (401, 403), status=status)
        status, _ = request(url, "/health", token="invalid-token")
        check("invalid_token_rejected", status in (401, 403, 404), status=status)
        status, body = request(url, "/v1/chat/completions", method="POST", token=a.token)
        check("a_writes_state", status == 200 and body.get("turns") == 1, status=status)
        status, body = request(url, "/health", token=a.token)
        check("a_reconnect_same_instance", status == 200 and body.get("turns") == 1
              and body.get("instance")==instance, status=status)
        await asyncio.wait_for(server.sessions.terminate.aio(a.token), timeout=20)
        status, _ = request(url, "/health", token=a.token)
        check("terminated_a_rejected", status in (401, 403, 404, 410), status=status)
        tokens.remove(a.token)
        b = await asyncio.wait_for(server.sessions.start.aio(idle_timeout=45), timeout=60)
        tokens.append(b.token)
        status, body = request(url, "/health", token=b.token)
        check("b_refused_or_fresh", status == 409 or status == 200
              and body.get("instance") != instance and body.get("turns") == 0
              and body.get("session") == b.session_id,
              status=status, reused_refused=status==409)
        report["ok"] = True
    except Exception as exc:
        report["failure_type"] = type(exc).__name__
    finally:
        for token in tokens:
            try:
                await asyncio.wait_for(server.sessions.terminate.aio(token), timeout=15)
            except Exception as exc:
                report.setdefault("cleanup_errors", []).append(type(exc).__name__)
        Path(os.environ["LUMINE_CPU_PROBE_RESULT"]).write_text(json.dumps(report,indent=2),encoding="utf-8")
        print(json.dumps(report), flush=True)
    if not report["ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    asyncio.run(main())
