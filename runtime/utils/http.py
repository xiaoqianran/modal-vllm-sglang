"""Minimal HTTP client for model APIs.

Retry *read-only* requests only. Never resubmit a generation POST
automatically because the server may have accepted the first request.
"""
import json
import os
import re
from urllib.parse import urlsplit
import time
import urllib.error
import urllib.request
from http.client import HTTPException
from runtime.tasks.task_lifecycle import SubmissionRejected


def modal_proxy_headers(service):
    """Require Proxy Auth before making a request that could start a GPU."""
    token = os.environ.get("MODAL_PROXY_TOKEN", "").strip()
    if token:
        if not re.fullmatch(r"wk-[A-Za-z0-9_-]+\.ws-[A-Za-z0-9_-]+", token):
            raise ValueError("Invalid MODAL_PROXY_TOKEN (expected wk-….ws-…)")
        return {"Authorization": "Bearer " + token}
    key = os.environ.get(f"{service}_MODAL_KEY")
    secret = os.environ.get(f"{service}_MODAL_SECRET")
    if not key or not secret:
        raise ValueError(f"Set {service}_MODAL_KEY and {service}_MODAL_SECRET")
    return {"Modal-Key": key, "Modal-Secret": secret}


def inference_headers(endpoint, headers):
    """Only attach ambient credentials to explicitly trusted Modal origins."""
    if headers is not None:
        return dict(headers)
    url = urlsplit(endpoint)
    if not (url.hostname or "").endswith(".modal.run"):
        return {}
    trusted = os.environ.get("MODAL_TRUSTED_ORIGINS", "").split(",")
    if (url.scheme != "https" or url.username is not None or url.password is not None
            or url.netloc != url.hostname or "https://" + url.hostname not in
            {origin.strip().rstrip("/") for origin in trusted}):
        raise ValueError("Set MODAL_TRUSTED_ORIGINS to the exact trusted HTTPS origin")
    if not os.environ.get("MODAL_PROXY_TOKEN", "").strip():
        raise ValueError("Set MODAL_PROXY_TOKEN")
    return modal_proxy_headers("MODAL")


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def request_bytes(url, payload=None, *, timeout=120, attempts=1, headers=None):
    if attempts < 1:
        raise ValueError("attempts must be >= 1")
    if payload is not None and attempts != 1:
        raise ValueError("POST retry is unsafe: use attempts=1")
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = dict(headers or {})
    if data is not None:
        headers.setdefault("Content-Type", "application/json")
    for attempt in range(attempts):
        req = urllib.request.Request(url, data=data, headers=headers)
        try:
            if any(k.lower() in {"authorization", "modal-secret"} for k in headers):
                opener = urllib.request.build_opener(_NoRedirect()).open
            else:
                opener = urllib.request.urlopen
            with opener(req, timeout=timeout) as response:
                return response.read()
        except urllib.error.HTTPError as exc:
            detail = exc.read(1500).decode("utf-8", errors="replace")
            if payload is not None and exc.headers.get("X-Generation-Rejected") == "1":
                raise SubmissionRejected("Gateway did not forward this generation; retry the task later") from exc
            if exc.code in (400, 401, 403, 404, 413, 422) or attempt == attempts - 1:
                raise RuntimeError(f"HTTP {exc.code}: {detail}") from exc
        except (urllib.error.URLError, TimeoutError, ConnectionError, HTTPException):
            if attempt == attempts - 1:
                raise
        time.sleep(2 * (attempt + 1))


def request_json(url, payload=None, *, timeout=120, attempts=1, headers=None):
    options = {"headers": headers} if headers else {}
    return json.loads(request_bytes(url, payload, timeout=timeout, attempts=attempts,
                                    **options).decode("utf-8-sig"))


def poll_job(fetch_status, *, timeout=3600, interval=2, max_interval=None,
             completed="completed", failed=("failed", "cancelled"), label="job"):
    ceiling = interval if max_interval is None else max_interval
    if timeout <= 0 or interval <= 0 or ceiling < interval:
        raise ValueError("Invalid timeout or polling interval")
    deadline = time.monotonic() + timeout
    previous, delay = None, interval
    while time.monotonic() < deadline:
        status = fetch_status()
        state = status.get("status")
        if state == completed:
            return status
        if state in failed:
            raise RuntimeError(f"{label} {state}: {status}")
        delay = min(ceiling, delay * 2) if state == previous else interval
        previous = state
        time.sleep(min(delay, max(0, deadline - time.monotonic())))
    raise TimeoutError(f"{label} exceeded {timeout}s")
