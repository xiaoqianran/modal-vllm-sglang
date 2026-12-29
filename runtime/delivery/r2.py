"""Optional private original-object delivery; HTTP remains the fallback.

The private deployment owns separate reader/writer secrets and one bounded CPU
worker. No bucket, credential or service is created by importing this module.
"""
import os
import re
import time
import uuid
from pathlib import Path
from urllib.parse import urlsplit

from runtime.tasks.artifacts import volume_artifact
from runtime.tasks.result_integrity import validate_media_record
from runtime.tasks.job_client import remote_record
from runtime.utils.media import media_suffix
from runtime.utils.outputs import validate_path_component

LEASE = 900
URL_TTL = 300
MAX_BYTES = 2 * 1024 ** 3


def config():
    if os.getenv("R2_DELIVERY_ENABLED") != "1":
        return None
    bucket = os.environ.get("R2_DELIVERY_BUCKET", "")
    endpoint = os.environ.get("R2_DELIVERY_ENDPOINT", "")
    reader = os.environ.get("R2_DELIVERY_READER_SECRET", "")
    writer = os.environ.get("R2_DELIVERY_WRITER_SECRET", "")
    if (not re.fullmatch(r"[a-z0-9][a-z0-9-]{1,61}[a-z0-9]", bucket)
            or bucket == "modal-media-cache-1229"
            or not re.fullmatch(r"https://[a-f0-9]{32}\.r2\.cloudflarestorage\.com", endpoint)
            or not reader or not writer or reader == writer):
        raise ValueError("R2 delivery requires a dedicated private bucket and distinct reader/writer secrets")
    return {"R2_DELIVERY_ENABLED": "1", "R2_DELIVERY_BUCKET": bucket,
            "R2_DELIVERY_ENDPOINT": endpoint, "R2_DELIVERY_READER_SECRET": reader,
            "R2_DELIVERY_WRITER_SECRET": writer}


def checked_artifact(task, prefix, record, kind):
    if (not re.fullmatch(r"[a-f0-9]{32}", task)
            or not re.fullmatch(r"model-results/[A-Za-z0-9_.-]+/api/" + re.escape(task), prefix)):
        raise ValueError("Task result identity mismatch")
    validate_path_component(prefix.split("/")[1])
    if kind not in {"image", "video", "audio"} or record.get("status") != "completed":
        raise ValueError("Task has no completed media")
    validate_media_record({"id": task, "kind": kind}, record)
    return volume_artifact(prefix, record, kind)


def object_store(settings):
    # boto3 is needed only by an explicitly enabled deployment.
    import boto3
    from botocore.config import Config
    from modal_benchmark.transfer.s3 import PrivateObjects
    client = boto3.client("s3", endpoint_url=settings["R2_DELIVERY_ENDPOINT"], region_name="auto",
                          config=Config(signature_version="s3v4", connect_timeout=5,
                                        read_timeout=30, retries={"max_attempts": 2},
                                        s3={"addressing_style": "path"}))
    return PrivateObjects(client, settings["R2_DELIVERY_BUCKET"])


class R2Delivery:
    def __init__(self, registry, store, spawn, *, endpoint, bucket, clock=time.time):
        self.registry, self.store, self.spawn, self.clock = registry, store, spawn, clock
        self.endpoint, self.bucket = urlsplit(endpoint), bucket

    def key(self, artifact):
        from modal_benchmark.transfer.s3 import object_key
        return object_key(artifact["sha256"], artifact["size"])

    def ready_url(self, artifact):
        try:
            key = self.key(artifact)
            receipt = self.registry.get(("ready", key))
            if (not receipt or receipt.get("key") != key
                    or receipt.get("sha256") != artifact["sha256"]
                    or receipt.get("size") != artifact["size"]):
                return None
            url = self.store.sign_get(receipt, expires=URL_TTL)
            signed = urlsplit(url)
            if (signed.scheme != "https" or signed.netloc != self.endpoint.netloc
                    or signed.path != f"/{self.bucket}/{key}" or not signed.query
                    or signed.fragment):
                return None
            return url
        except Exception:
            # No signed URL or infrastructure details in fallback/logs.
            return None

    def request(self, task, artifact):
        if artifact["size"] > MAX_BYTES:
            return "unsupported"
        if self.ready_url(artifact):
            return "ready"
        key = self.key(artifact)
        now = self.clock()
        slot = int(now // LEASE)
        # A previous-window reservation may still be live. The CPU pool is
        # serialized even across a clock-window boundary or ambiguous spawn.
        for n in (slot, slot - 1):
            claim = self.registry.get(("claim", key, n))
            if claim and claim["expires"] > now:
                return "unavailable" if claim["state"] == "ready" else claim["state"]
        record = {"token": uuid.uuid4().hex, "expires": now + LEASE, "state": "queued"}
        if not self.registry.put(("claim", key, slot), record, skip_if_exists=True):
            return "queued"
        try:
            self.spawn(task, artifact, slot, record["token"])
        except Exception:
            # A submit acknowledgement may have been lost. Do not redispatch
            # automatically; authenticated content remains available.
            pass
        return "queued"


def prepare_original(registry, store, volume, mount, task, artifact, slot, token, *, clock=time.time):
    """Only the bounded CPU function calls this; the task record is re-read."""
    from modal_benchmark.transfer.s3 import object_key
    key = object_key(artifact["sha256"], artifact["size"])
    claim_key = ("claim", key, slot)
    claim = registry.get(claim_key)
    if (not claim or claim.get("token") != token or claim["expires"] <= clock()
            or claim.get("state") != "queued"):
        return "expired"
    try:
        prefix, name = artifact["path"].rsplit("/", 1)
        record = remote_record(volume, prefix, task)
        if checked_artifact(task, prefix, record or {}, artifact["type"]) != artifact:
            raise ValueError("Source receipt changed")
        if artifact["size"] > MAX_BYTES:
            raise ValueError("Source exceeds R2 delivery limit")
        root = Path(mount).resolve()
        source = (root / artifact["path"]).resolve()
        if not source.is_relative_to(root) or source.name != name or source.stat().st_size != artifact["size"]:
            raise ValueError("Source not committed in mount")
        with source.open("rb") as stream:
            suffix = media_suffix(stream.read(32), artifact["type"])
            if source.suffix.lower().replace(".jpeg", ".jpg") != suffix:
                raise ValueError("Source media mismatch")
            stream.seek(0)
            import mimetypes
            receipt = store.prepare(stream, artifact["sha256"], artifact["size"],
                                    mimetypes.guess_type(name)[0] or "application/octet-stream")
        if (receipt.get("key") != key or receipt.get("sha256") != artifact["sha256"]
                or receipt.get("size") != artifact["size"] or not receipt.get("etag")):
            raise ValueError("Invalid verified object receipt")
        registry[("ready", key)] = receipt
        state = "ready"
    except Exception:
        state = "failed"
    registry[claim_key] = {**claim, "state": state}
    return state


def registry_for(app_name):
    import modal
    from runtime.tasks.task_identity import intent_digest
    # New config/bucket never inherits another destination's signing receipts.
    namespace = intent_digest([app_name, os.environ["R2_DELIVERY_BUCKET"],
                               os.environ["R2_DELIVERY_ENDPOINT"]])[:24]
    return modal.Dict.from_name("media-r2-" + namespace, create_if_missing=True)


def configured_delivery():
    settings = config()
    if settings is None:
        return None
    import modal
    app_name = os.environ["R2_DELIVERY_APP"]
    worker = modal.Function.from_name(app_name, "prepare_r2_original")
    return R2Delivery(registry_for(app_name), object_store(settings), worker.spawn,
                      endpoint=settings["R2_DELIVERY_ENDPOINT"], bucket=settings["R2_DELIVERY_BUCKET"])


def deployment_options(app, image):
    """Register only on explicitly configured deployments; no HF intent changes."""
    settings = config()
    if settings is None:
        return {}
    import modal
    from runtime.config.storage import VOLUME_MOUNT, VOLUME_SUB_PATH, runtime_volume_name
    app_name = app.name
    if app_name != "modal-vllm-sglang-tasks":
        raise ValueError("Only the private media tasks app may own the R2 worker")
    env = {**settings, "R2_DELIVERY_APP": app_name}
    image = image.pip_install("modal-benchmark>=1.6.0,<2", "boto3>=1.35,<2").env(env)
    source = modal.Volume.from_name(runtime_volume_name(), create_if_missing=False, version=2)
    writer = modal.Secret.from_name(settings["R2_DELIVERY_WRITER_SECRET"],
                                    required_keys=["AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"])
    reader = modal.Secret.from_name(settings["R2_DELIVERY_READER_SECRET"],
                                    required_keys=["AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"])

    @app.function(name="prepare_r2_original", image=image, cpu=.5, memory=1024, timeout=600,
                  min_containers=0, max_containers=1, scaledown_window=2, retries=0,
                  volumes={VOLUME_MOUNT: source.with_mount_options(read_only=True, sub_path=VOLUME_SUB_PATH)},
                  secrets=[writer])
    def prepare(task, artifact, slot, token):
        source.reload()
        return prepare_original(registry_for(app_name), object_store(settings), source,
                                VOLUME_MOUNT, task, artifact, slot, token)

    return {"image": image, "secrets": [reader]}
