"""Optional private async API over existing Modal SDK model workers."""
import logging
import mimetypes
import re
import uuid
import modal

from concurrent.futures import Future
from threading import Lock, BoundedSemaphore
from orchestration.sdk import Backend
from runtime.tasks.task_identity import intent_digest
from runtime.tasks.task_spec import execution_signature, prepare
from runtime.tasks.job_client import remote_cache_fingerprint, remote_record
from runtime.config.storage import volume_key

SERVICES = {"image": "moss", "video": "pika", "audio": "ace-music"}
ROUTES = {"image": "/v1/images/generations", "video": "/v1/videos", "audio": "/v1/audio/generations"}


logger = logging.getLogger(__name__)


class SingleFlight:
    """Share only concurrent reads. Never cache a mutable result."""
    def __init__(self):
        self.lock = Lock()
        self.active = {}

    def read(self, key, fn):
        with self.lock:
            current = self.active.get(key)
            if current is None:
                self.active[key] = current = Future()
                owner = True
            else:
                owner = False
        if not owner:
            return current.result()
        try:
            result = fn()
            current.set_result(result)
            return result
        except BaseException as exc:
            current.set_exception(exc)
            raise
        finally:
            with self.lock:
                del self.active[key]


def build_api(specs, jobs, volume, *, backend=None, r2=None):
    from fastapi import FastAPI, HTTPException, Header, Response
    from fastapi.responses import StreamingResponse
    api = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    backend = backend if backend is not None else Backend()
    reads = SingleFlight()
    downloads = BoundedSemaphore(4)
    submissions = BoundedSemaphore(8)

    def busy():
        return HTTPException(429, "Capacity busy", headers={"Retry-After": "2"})

    def submitter(kind):
        def submit(body: dict, response: Response,
                   key: str | None = Header(default=None, alias="Idempotency-Key")):
            if key is not None and not re.fullmatch(r"[A-Za-z0-9_.:-]{1,128}", key):
                raise HTTPException(422, "Invalid Idempotency-Key")
            if not submissions.acquire(blocking=False):
                raise busy()
            try:
                return accept(kind, body, key, response)
            finally:
                submissions.release()
        submit.__name__ = "submit_" + kind
        return submit

    def accept(kind, body, key, response):
        service = body.get("service", SERVICES[kind])
        spec = specs.get(service) if isinstance(service, str) else None
        if not spec or spec["kind"] != kind:
            raise HTTPException(422, "Unknown service for this route")
        ident = intent_digest(["task-v2", key])[:32] if key else uuid.uuid4().hex
        payload = body.copy()
        payload.pop("service", None)
        if payload.pop("model", spec["model"]) != spec["model"]:
            raise HTTPException(422, "Model mismatch")
        item = dict(id=ident, prompt=payload.pop("prompt", None), seed=payload.pop("seed", 42),
                    operation=payload.pop("operation", spec["operation"]))
        for field in ("first_frame_base64", "last_frame_base64"):
            if field in payload:
                item[field] = payload.pop(field)
        item["params"] = payload
        try:
            _, signature = prepare(spec, item)
        except (ValueError, TypeError, KeyError, AttributeError) as exc:
            raise HTTPException(422, "Invalid generation parameters") from exc
        prefix = "model-results/" + service + "/api/" + ident
        response.headers["Location"] = "/v1/tasks/" + ident
        response.headers["Retry-After"] = "2"

        def receipt(row):
            if not isinstance(row, dict) or row.get("intent_hash") != signature:
                raise HTTPException(409, "Idempotency key already used for another request")
            return {"id": ident, "status": row["status"], "service": service}

        previous = jobs.get(ident) if key else None
        if previous is not None:
            return receipt(previous)
        try:
            fp = reads.read(("cache", service), lambda: remote_cache_fingerprint(spec, volume))
        except Exception as exc:
            raise HTTPException(503, "Model weights unavailable") from exc
        row = dict(id=ident, prefix=prefix, kind=kind, intent_hash=signature,
                   execution_hash=execution_signature(signature, fp), status="submitting")
        # Reserve before contacting the GPU. Only the atomic winner may submit.
        if not jobs.put(ident, row, skip_if_exists=True):
            return receipt(jobs.get(ident))
        try:
            call = backend.submit(spec, item, prefix, fp)
            row = dict(row, call_id=call, status="submitted")
        except Exception as exc:
            logger.warning("Task %s submission uncertain (%s)", ident, type(exc).__name__)
            # Lost acknowledgement: SDK ledger and Volume remain authoritative.
            row = dict(row, status="uncertain")
        try:
            jobs[ident] = row
        except Exception as exc:
            # The write may have committed. Never overwrite a valid receipt.
            logger.warning("Task %s receipt write unconfirmed (%s)", ident, type(exc).__name__)
        return receipt(row)

    for kind, route in ROUTES.items():
        api.post(route, status_code=202)(submitter(kind))

    def resolve(id):
        info = jobs.get(id)
        if not info:
            raise HTTPException(404, "Unknown task")
        if isinstance(info, dict):
            record = backend.poll(info)
            state = "pending" if info.get("call_id") or isinstance(backend.accepted_submission_call(info), str) else "uncertain"
            return info["prefix"], record or {"status": state}
        # Existing v1 tasks have only a prefix and a Modal call ID.
        prefix, call = info
        record = remote_record(volume, prefix, id)
        if not record or record.get("status") == "collecting":
            try:
                record = modal.FunctionCall.from_id(call).get(timeout=0)
            except (TimeoutError, modal.exception.TimeoutError):
                return prefix, {"status": "pending"}
            except modal.exception.RemoteError:
                return prefix, {"status": "failed"}
        return prefix, record

    def lookup(id):
        if not re.fullmatch("[a-f0-9]{32}", id):
            raise HTTPException(404, "Unknown task")
        try:
            return reads.read(("task", id), lambda: resolve(id))
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(503, "Task outcome unavailable", headers={"Retry-After": "2"}) from exc

    @api.get("/v1/tasks/{id}")
    def status(id: str, response: Response):
        _, record = lookup(id)
        if record["status"] not in ("completed", "failed", "cancelled"):
            response.headers["Retry-After"] = "2"
        return {"id": id, "status": record["status"], "bytes": record.get("bytes")}

    class LimitedStream(StreamingResponse):
        async def __call__(self, scope, receive, send):
            if not downloads.acquire(blocking=False):
                from fastapi.responses import JSONResponse
                return await JSONResponse({"detail": "Downloads busy"}, status_code=429,
                                          headers={"Retry-After": "2"})(scope, receive, send)
            try:
                await super().__call__(scope, receive, send)
            finally:
                downloads.release()

    def completed_result(id):
        prefix, record = lookup(id)
        if record["status"] != "completed":
            raise HTTPException(409, "Task not completed")
        name = record.get("file")
        if not isinstance(name, str) or not re.fullmatch(re.escape(id) + r"\.(png|jpeg|jpg|mp4|flac|wav|mp3|webp)", name):
            raise HTTPException(502, "Invalid result reference")
        return prefix, record, mimetypes.guess_type(name)[0] or "application/octet-stream"

    def verified_result(id):
        from runtime.delivery.r2 import checked_artifact
        prefix, record, media_type = completed_result(id)
        try:
            artifact = checked_artifact(id, prefix, record, media_type.split("/", 1)[0])
        except (ValueError, TypeError, KeyError):
            raise HTTPException(502, "Verified delivery receipt unavailable")
        return artifact, media_type

    @api.get("/v1/tasks/{id}/delivery")
    def delivery(id: str, response: Response):
        artifact, media_type = verified_result(id)
        response.headers["Cache-Control"] = "private, no-store"
        fallback = "/v1/tasks/" + id + "/content"
        description = {"version": 1, "id": id, "size": artifact["size"],
                "sha256": artifact["sha256"], "media_type": media_type,
                "transport": "http", "url": fallback,
                "proxy_auth_required": True, "range_supported": False}
        if r2 is not None:
            url = r2.ready_url(artifact)
            if url:
                from runtime.delivery.r2 import URL_TTL
                description.update(transport="r2", url=url, fallback_url=fallback,
                                   proxy_auth_required=False, expires_in=URL_TTL)
        return description

    @api.post("/v1/tasks/{id}/prepare-r2", status_code=202)
    def prepare_r2(id: str, response: Response):
        artifact, _ = verified_result(id)
        response.headers["Cache-Control"] = "private, no-store"
        fallback = "/v1/tasks/" + id + "/content"
        if r2 is None:
            raise HTTPException(503, "Private object delivery is not enabled")
        try:
            state = r2.request(id, artifact)
        except Exception:
            state = "unavailable"
        return {"id": id, "state": state, "fallback_url": fallback}

    @api.get("/v1/tasks/{id}/content")
    def content(id: str):
        prefix, record, media_type = completed_result(id)
        def chunks():
            yield from volume.read_file(volume_key("/" + prefix + "/" + record["file"]))
        return LimitedStream(chunks(), media_type=media_type,
                             headers={"Cache-Control": "private, no-store"})
    return api


def tasks():
    from orchestration.sdk import model_specs
    backend = Backend()
    specs = {k: v for k, v in model_specs().items() if v["kind"] in SERVICES}
    from runtime.delivery.r2 import configured_delivery
    try:
        r2 = configured_delivery()
    except Exception:
        r2 = None
        logger.warning("Private object delivery unavailable; using HTTP fallback")
    return build_api(specs, modal.Dict.from_name("media-tasks-v1", create_if_missing=True),
                     backend.volume, backend=backend, r2=r2)


def register(app, image):
    web = modal.asgi_app(requires_proxy_auth=True)(tasks)
    web = modal.concurrent(max_inputs=16, target_inputs=12)(web)
    return app.function(image=image, cpu=0.5, min_containers=0, scaledown_window=30, timeout=600)(web)
