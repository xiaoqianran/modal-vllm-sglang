"""Shared image/video admission gateway, with optional keyframe staging."""
import json
import os
import re
import shutil
import threading
import time
import urllib.error
import urllib.request
import uuid
from http.client import HTTPException
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import quote, urlparse
from runtime.utils.media import MAX_FRAME, decode_frame as _decode_frame
from runtime.config.model_spec import operations, operation_spec, parameters
from runtime.utils.files import read_json

SPEC = None
SG_PORT, PROXY_PORT = 30010, 30020

UPSTREAM = f"http://127.0.0.1:{SG_PORT}"
FRAME_DIR = Path(os.environ.get("MODEL_FRAME_STAGING_DIR", "/tmp/model-keyframes"))
MAX_REQUEST = 64 * 1024 * 1024
FRAME_JOBS = {}
FRAME_LOCK = threading.Lock()


def clean_finished_frames():
    with FRAME_LOCK:
        jobs = list(FRAME_JOBS.items())
    for job, paths in jobs:
        try:
            with urllib.request.urlopen(UPSTREAM + "/v1/videos/" + quote(job, safe=""), timeout=5) as response:
                state = json.load(response)
            if state.get("status") not in {"completed", "failed", "cancelled"}:
                continue
            for path in paths:
                path.unlink(missing_ok=True)
            with FRAME_LOCK:
                FRAME_JOBS.pop(job, None)
        except (OSError, ValueError, HTTPException):
            # Unknown jobs/submissions retain their inputs until the container exits.
            continue


def stage_frames(payload):
    """Convert bounded inline images to local files for keyframe APIs."""
    data = dict(payload)
    first, last = data.pop("first_frame_base64", None), data.pop("last_frame_base64", None)
    if first is None and last is None:
        return data
    if first is None or last is None or data.get("conditions"):
        raise ValueError("Provide both inline frames and no manual conditions")
    decoded = [_decode_frame(raw) for raw in (first, last)]
    FRAME_DIR.mkdir(parents=True, exist_ok=True)
    conditions = []
    for (blob, suffix), index in zip(decoded, (0, -1)):
        destination = FRAME_DIR / (uuid.uuid4().hex + suffix)
        destination.write_bytes(blob)
        conditions.append({"type": "image", "uri": destination.resolve().as_uri(),
                           "role": "keyframe", "frame_index": index})
    data["conditions"] = conditions
    return data


def prepare_request(payload, spec):
    if not isinstance(payload, dict):
        raise ValueError("Request must be a JSON object")
    candidates = [name for name in operations(spec)
                  if operation_spec(spec, name)["defaults"].get("task") == payload.get("task")]
    if len(candidates) != 1:
        raise ValueError("Unknown video task")
    op = operation_spec(spec, candidates[0])
    allowed = set(parameters(op, {})) | {"prompt", "seed", "first_frame_base64", "last_frame_base64"}
    if payload.keys() - allowed:
        raise ValueError("Unsupported video request fields")
    if not isinstance(payload.get("prompt"), str) or not payload["prompt"].strip():
        raise ValueError("Nonempty prompt required")
    if type(payload.get("seed")) is not int or not 0 <= payload["seed"] < 2**32:
        raise ValueError("uint32 seed required")
    canonical = parameters(op, {key: payload[key] for key in op["options"] if key in payload})
    for key, value in canonical.items():
        if key not in op["options"] and key in payload and payload[key] != value:
            raise ValueError(f"Fixed parameter cannot be overridden: {key}")
    for field in ("first_frame", "last_frame"):
        present = field + "_base64" in payload
        if present != (field in op["inputs"]):
            raise ValueError("Frames do not match this operation")
    canonical.update({key: value for key, value in payload.items() if key in {"prompt", "seed", "first_frame_base64", "last_frame_base64"}})
    return stage_frames(canonical)


def tela_payload(payload, kind):
    """Expose only the basic warm renderer, never local file or CLI options."""
    allowed = {"prompt", "size", "seed"}
    if kind == "video":
        allowed.add("frames")
    else:
        allowed.add("response_format")
    if payload.keys() - allowed:
        raise ValueError("Unsupported Tela fields")
    if not isinstance(payload.get("prompt"), str) or not payload["prompt"].strip():
        raise ValueError("Nonempty prompt required")
    if type(payload.get("seed")) is not int or not 0 <= payload["seed"] < 2**32:
        raise ValueError("uint32 seed required")
    size = payload.get("size")
    if not isinstance(size, str) or not re.fullmatch(r"[1-9][0-9]{1,4}x[1-9][0-9]{1,4}", size):
        raise ValueError("Expected WIDTHxHEIGHT")
    w, h = map(int, size.split("x"))
    if w % 32 or h % 32 or w*h > (4194304 if kind == "video" else 16777216):
        raise ValueError("Invalid Tela dimensions")
    if kind == "image":
        if payload.get("response_format", "b64_json") != "b64_json":
            raise ValueError("Only b64_json supported")
        return dict(payload, response_format="b64_json", output_format="png", n=1)
    frames = payload.get("frames", 124)
    if type(frames) is not int or not 5 <= frames <= 362 or (frames - 5) % 17:
        raise ValueError("Expected 5+17k frames")
    return dict(payload, frames=frames, audio="generate")


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_request(self, code="-", size="-"):
        path = urlparse(self.path).path
        if (self.command == "GET" and code == 200
                and path.startswith("/v1/videos/")
                and path.count("/") == 3):
            return
        super().log_request(code, size)

    def _fail(self, code, message, *, rejected=False):
        body = json.dumps({"error": str(message)}).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        if rejected:
            self.send_header("X-Generation-Rejected", "1")
        self.end_headers()
        self.wfile.write(body)

    def _forward(self, method):
        if SPEC.get("tela"):
            # Modal selects the parameterized GPU pool using ?kind=image|video.
            self.path = self.path.split("?", 1)[0]
            if method == "GET" and not (self.path == "/health" or
                    (SPEC["kind"] == "video" and
                     re.fullmatch(r"/v1/videos/[A-Za-z0-9_-]+(/content)?", self.path))):
                return self._fail(404, "Unknown Tela endpoint")
        edit = (method == "POST" and self.path == "/v1/images/edits"
                and SPEC["kind"] == "image" and SPEC.get("enable_image_edits") is True)
        if not (edit or self.path == "/health" or self.path == "/v1/models"
                or self.path == "/v1/images/generations"
                or self.path == "/v1/videos"
                or self.path.startswith("/v1/videos/")):
            return self._fail(404, "Unknown endpoint")
        upstream_path = self.path
        chat_image = False
        body = None
        content_type = "application/json"
        if method == "POST":
            try:
                length = int(self.headers.get("Content-Length", 0))
            except ValueError:
                return self._fail(400, "Invalid Content-Length")
            if not 0 < length <= MAX_REQUEST + (1024 * 1024 if edit else 0):
                return self._fail(413, "Request too large or empty")
            body = self.rfile.read(length)
            endpoint = "/v1/videos" if SPEC["kind"] == "video" else "/v1/images/generations"
            if edit:
                content_type = self.headers.get("Content-Type", "")
                if not content_type.lower().startswith("multipart/form-data;"):
                    return self._fail(415, "Image editing requires multipart/form-data")
            else:
                if self.path != endpoint:
                    return self._fail(405, "Unsupported generation endpoint")
                try:
                    payload = json.loads(body)
                    if not isinstance(payload, dict):
                        raise ValueError("Request must be a JSON object")
                    if SPEC.get("tela"):
                        payload = tela_payload(payload, SPEC["kind"])
                    if SPEC.get("frame_transport") == "keyframes":
                        payload = prepare_request(payload, SPEC)
                    if SPEC.get("image_protocol") == "omni_chat":
                        from runtime.serving.inference_api import omni_chat_payload
                        payload = omni_chat_payload(payload)
                        upstream_path = "/v1/chat/completions"
                        chat_image = True
                    body = json.dumps(payload).encode("utf-8")
                except (ValueError, KeyError, TypeError) as exc:
                    return self._fail(400, exc)
        ensure_engine = getattr(self.server, "ensure_engine", None)
        if ensure_engine is not None:
            try:
                ensure_engine()
            except Exception as exc:
                self.log_error("Engine startup failed: %s", exc)
                # No upstream request has been issued.
                return self._fail(503, "Engine initialization failed", rejected=method == "POST")
        req = urllib.request.Request(
            UPSTREAM + upstream_path, data=body, method=method,
            headers={"Content-Type": content_type} if body else {},
        )
        try:
            try:
                upstream = urllib.request.urlopen(req, timeout=SPEC.get("timeout", 7200))
            except urllib.error.HTTPError as exc:
                upstream = exc
            if method == "POST":
                with upstream:
                    response = upstream.read()
                    code = upstream.status
                    content_type = upstream.headers.get("Content-Type", "application/json")
                # Read the complete engine response before replying to the caller.
                # Reject malformed success responses without inventing a task ID.
                if 200 <= code < 300:
                    if chat_image:
                        from runtime.serving.inference_api import omni_chat_result
                        response = json.dumps(omni_chat_result(json.loads(response))).encode("utf-8")
                    if SPEC["kind"] == "image" and SPEC.get("image_output_directory"):
                        result = json.loads(response)
                        for entry in result.get("data", []):
                            if not entry.get("b64_json") or not entry.get("file_path"):
                                continue
                            path = Path(entry["file_path"])
                            root = Path(SPEC["image_output_directory"]).resolve()
                            if path.is_absolute() and not path.is_symlink() and path.resolve().parent == root:
                                path.unlink(missing_ok=True)
                            entry.pop("file_path", None)
                        response = json.dumps(result).encode("utf-8")
                    if SPEC["kind"] == "video":
                        result = json.loads(response)
                        value = result.get("id") if isinstance(result, dict) else None
                        if type(value) not in (str, int) or not str(value).strip():
                            raise ValueError("Video submission response has no id")
                        if SPEC.get("frame_transport") == "keyframes" and payload.get("conditions"):
                            paths = [Path(urllib.request.url2pathname(urlparse(c["uri"]).path)) for c in payload["conditions"]]
                            with FRAME_LOCK:
                                FRAME_JOBS[str(value)] = paths
        except (OSError, ValueError, KeyError, IndexError, TypeError, HTTPException, urllib.error.URLError):
            return self._fail(503, "Engine response unavailable; generation acceptance may be unknown")
        if method == "POST":
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(response)))
            self.end_headers()
            self.wfile.write(response)
            return
        with upstream:
            self.send_response(upstream.status)
            for key in ("Content-Type", "Content-Length"):
                value = upstream.headers.get(key)
                if value:
                    self.send_header(key, value)
            # Use connection-close framing if the upstream length is unknown.
            self.send_header("Connection", "close")
            self.end_headers()
            shutil.copyfileobj(upstream, self.wfile, length=1024 * 1024)
            self.close_connection = True

    def do_GET(self):
        self._handle("GET")

    def do_POST(self):
        self._handle("POST")

    def _handle(self, method):
        try:
            self._forward(method)
        except (OSError, HTTPException) as exc:
            # Headers may already be sent; close rather than append an error body.
            self.close_connection = True
            self.log_error("Response interrupted: %s", exc)


def make_server(spec, *, ensure_engine=None):
    """Bind the shared HTTP gateway before engine startup in lazy mode."""
    global SPEC, UPSTREAM, SG_PORT, PROXY_PORT
    SPEC = spec
    SG_PORT = SPEC.get("port", 8000)
    PROXY_PORT = SPEC.get("proxy_port", SG_PORT + 1)
    UPSTREAM = f"http://127.0.0.1:{SG_PORT}"
    server = ThreadingHTTPServer(("0.0.0.0", PROXY_PORT), Handler)
    server.ensure_engine = ensure_engine
    return server


def serve_gateway(server):
    done = threading.Event()

    def clean_frames():
        while not done.wait(600):
            clean_finished_frames()

    if SPEC.get("frame_transport") == "keyframes":
        threading.Thread(target=clean_frames, daemon=True).start()
    try:
        server.serve_forever()
    finally:
        done.set()


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    spec = read_json(args.config)
    upstream = f"http://127.0.0.1:{spec.get('port', 8000)}"
    # In eager snapshot mode, expose the gateway only after engine readiness.
    while True:
        try:
            with urllib.request.urlopen(upstream + "/health", timeout=2) as r:
                if r.status == 200:
                    break
        except (urllib.error.URLError, TimeoutError):
            pass
        time.sleep(3)
    print("Engine ready; starting shared generation gateway", flush=True)
    with make_server(spec) as server:
        serve_gateway(server)


if __name__ == "__main__":
    main()
