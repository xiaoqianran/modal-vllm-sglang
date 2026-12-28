"""ACE Music Flash v0.3.2 loopback HTTP adapter (SDK-only)."""
import json
import re
import time
from pathlib import Path
from tempfile import mkdtemp
from urllib.error import URLError
from urllib.request import ProxyHandler, Request, build_opener

from runtime.utils.media import audio_format

MAX_JSON = 65536
MAX_AUDIO = 256 * 1024 * 1024


def local_model_view(source):
    """Keep ACE's runtime lock outside the immutable shared model inventory."""
    view = Path(mkdtemp(prefix="ace-music-models-"))
    for child in Path(source).iterdir():
        (view / child.name).symlink_to(child.resolve(), target_is_directory=child.is_dir())
    return view


def prepare_model_paths(paths):
    return {**paths, "model": local_model_view(paths["model"])}


def kernel_cache_env(spec, namespace):
    from runtime.config.model_cache import cache_directory
    root = cache_directory(spec) + "/engine-cache/" + namespace
    return {
        "VLLM_CACHE_ROOT": root + "/vllm",
        "TRITON_CACHE_DIR": root + "/triton",
        "TORCHINDUCTOR_CACHE_DIR": root + "/inductor",
        "CUDA_CACHE_PATH": root + "/cuda",
    }


class AceMusicClient:
    def __init__(self, port):
        self.url = f"http://127.0.0.1:{port}"
        self.opener = build_opener(ProxyHandler({}))

    def _read(self, path, *, deadline, body=None, limit=MAX_JSON):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("ACE Music request deadline")
        request = Request(self.url + path, data=body, headers={"Content-Type": "application/json"})
        with self.opener.open(request, timeout=min(remaining, 30)) as response:
            data = response.read(limit + 1)
        if len(data) > limit:
            raise ValueError("ACE Music response exceeds byte limit")
        return data

    def _json(self, path, *, deadline, body=None):
        data = json.loads(self._read(path, deadline=deadline, body=body))
        if not isinstance(data, dict):
            raise ValueError("Invalid ACE Music response")
        return data

    def _request_body(self, payload):
        data = {key: payload[key] for key in ("duration", "lyrics", "abc", "seed") if key in payload}
        data["caption"] = payload["prompt"]
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        if len(body) > MAX_JSON:
            raise ValueError("ACE Music request exceeds 64 KiB")
        return body

    def validate_payload(self, payload):
        return self._request_body(payload)

    def score_details(self, session):
        """Mirror ACE v0.3.2 CLI details: the score lives in paged events."""
        result = {"score": "", "plan": {}}
        deadline = time.monotonic() + 30
        for offset in range(0, 65536, 256):
            raw = self._read(f"/api/sessions/{session}/events?since={offset}",
                             deadline=deadline, limit=8 * 1024 * 1024)
            events = json.loads(raw)["events"]
            for event in events:
                if event.get("event") in {"abc", "abc_final"}:
                    result["score"] = event["text"].strip()
                elif event.get("event") == "metadata":
                    result["plan"] = event["metadata"]
            if len(events) < 256:
                return result
        raise ValueError("Too many ACE events")

    def generate(self, payload, *, timeout):
        audio, _ = self.generate_session(payload, timeout=timeout)
        return audio, ".flac"

    def generate_session(self, payload, *, timeout):
        deadline = time.monotonic() + timeout
        body = self._request_body(payload)
        # Submit once. An ambiguous POST must never be automatically repeated.
        job = self._json("/api/sessions", deadline=deadline, body=body)
        session = job.get("id")
        if not isinstance(session, str) or not re.fullmatch(r"[0-9a-f]{32}", session):
            raise ValueError("Invalid ACE Music session ID")
        path = "/api/sessions/" + session
        while True:
            status = job.get("status")
            if status == "complete":
                audio = self._read(path + "/flac", deadline=deadline, limit=MAX_AUDIO)
                if audio_format(audio)[0] != ".flac":
                    raise ValueError("ACE Music did not return FLAC")
                return audio, job
            if status not in {"created", "queued", "running"}:
                raise RuntimeError(f"ACE Music generation stopped: {status}")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("ACE Music generation deadline")
            time.sleep(min(1, remaining))
            job = self._json(path, deadline=deadline)


def build_client(spec):
    return AceMusicClient(spec["port"])


def wait_ready(process, spec, *, timeout):
    client = build_client(spec)
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError("ACE Music service exited during startup")
        try:
            info = client._json("/api/info", deadline=min(deadline, time.monotonic() + 3))
        except (URLError, OSError):
            info = {}
        if info.get("readiness") == "ready":
            return
        if info.get("readiness") == "failed":
            raise RuntimeError("ACE Music model initialization failed")
        time.sleep(max(0, min(1, deadline - time.monotonic())))
    raise TimeoutError("ACE Music startup deadline")
