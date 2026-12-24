"""Media receipts and content-verified cloud image references."""
import base64
import hashlib
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath
import re
from typing import NotRequired, TypedDict

from runtime.utils.media import MAX_FRAME, MAX_EDIT_IMAGE, image_format, media_suffix
from runtime.config.storage import volume_key


class Artifact(TypedDict):
    """Keep the existing local and Volume receipt keys on the wire."""
    type: str
    path: str
    size: int
    sha256: str
    storage: NotRequired[str]
    source: NotRequired[object]


def artifact_record(kind, path, size, sha256, *, storage=None) -> Artifact:
    result = Artifact(type=kind, path=path, size=size, sha256=sha256)
    if storage is not None:
        result["storage"] = storage
    return result


IMAGE_FIELDS = ("first_frame", "last_frame", "image")
MEDIA_FIELDS = (*IMAGE_FIELDS, "video")
MAX_VIDEO_INPUT = 512 * 1024 * 1024

def media_kind(field):
    return "video" if field == "video" else "image"

def media_limit(field):
    return MAX_VIDEO_INPUT if field == "video" else image_limit(field)

def input_reference(value, field):
    return media_reference(value, max_bytes=media_limit(field), kind=media_kind(field))

def image_limit(field):
    return MAX_EDIT_IMAGE if field == "image" else MAX_FRAME


def image_reference(value, *, max_bytes=MAX_FRAME):
    return media_reference(value, max_bytes=max_bytes, kind="image")


def media_reference(value, *, max_bytes, kind):
    if not isinstance(value, dict) or set(value) != {"path", "sha256", "size"}:
        raise ValueError(f"Cloud {kind} needs path, sha256 and size")
    path = value["path"]
    if (not isinstance(path, str) or not path or "\\" in path
            or PurePosixPath(path).is_absolute() or ".." in path.split("/")
            or PurePosixPath(path).as_posix() != path
            or path.split("/")[0] not in {"model-results", "workflow-inputs"}):
        raise ValueError(f"Invalid cloud {kind} path")
    if not isinstance(value["sha256"], str) or not re.fullmatch("[0-9a-f]{64}", value["sha256"]):
        raise ValueError(f"Invalid cloud {kind} SHA256")
    if type(value["size"]) is not int or not 0 < value["size"] <= max_bytes:
        raise ValueError(f"Cloud {kind} must be 1 byte to {max_bytes // (1024 * 1024)} MiB")
    return dict(value)


def copy_verified_video(chunks, ref, target):
    """Copy and check exact bytes; no in-memory video materialization."""
    digest = hashlib.sha256()
    size = 0
    for chunk in chunks:
        size += len(chunk)
        if size > ref["size"]:
            raise ValueError("Video input exceeds declared size")
        digest.update(chunk)
        target.write(chunk)
    if size != ref["size"] or digest.hexdigest() != ref["sha256"]:
        raise ValueError("Video input content mismatch")
    target.seek(0)
    media_suffix(target.read(32), "video")
    target.seek(0)


def read_video(ref, volume, destination, mount_root=None):
    ref = input_reference(ref, "video")
    with destination.open("w+b") as stream:
        if mount_root is not None:
            root = Path(mount_root).resolve()
            try:
                local = (root / ref["path"]).resolve()
                if local.is_relative_to(root) and local.is_file():
                    with local.open("rb") as source:
                        copy_verified_video(iter(lambda: source.read(1024 * 1024), b""), ref, stream)
                    return
            except (OSError, ValueError):
                stream.seek(0)
                stream.truncate()
        copy_verified_video(volume.read_file(volume_key("/" + ref["path"])), ref, stream)


def freeze_video(source, destination, ref):
    destination.parent.mkdir(parents=True, exist_ok=True)
    from runtime.utils.files import replace_with_retry
    with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as temp:
        staged = Path(temp.name)
    try:
        with source.open("rb") as stream, staged.open("w+b") as target:
            copy_verified_video(iter(lambda: stream.read(1024 * 1024), b""), ref, target)
        if destination.exists():
            from runtime.utils.files import sha256_file
            if destination.stat().st_size != ref["size"] or sha256_file(destination) != ref["sha256"]:
                raise ValueError("Conflicting frozen video input")
        else:
            replace_with_retry(staged, destination)
    finally:
        staged.unlink(missing_ok=True)


def verified_image(chunks, ref):
    data = bytearray()
    digest = hashlib.sha256()
    for chunk in chunks:
        if len(data) + len(chunk) > ref["size"]:
            raise ValueError("Cloud image size mismatch")
        digest.update(chunk)
        data.extend(chunk)
    if len(data) != ref["size"] or digest.hexdigest() != ref["sha256"]:
        raise ValueError("Cloud image content mismatch")
    image_format(data)
    return bytes(data)


def read_image(ref, volume, mount_root=None):
    ref = image_reference(ref, max_bytes=MAX_EDIT_IMAGE)
    # A snapshot/container mount can lag behind the committed SDK view.
    # Reuse only exact, content-verified mounted bytes; otherwise use the
    # existing authoritative SDK read. Never reload open model mmap files.
    if mount_root is not None:
        root = Path(mount_root).resolve()
        try:
            local = (root / ref["path"]).resolve()
            if local.is_relative_to(root) and local.is_file():
                with local.open("rb") as stream:
                    return verified_image(iter(lambda: stream.read(1024 * 1024), b""), ref)
        except (OSError, ValueError):
            pass
    return verified_image(volume.read_file(volume_key("/" + ref["path"])), ref)


def _read_frame(ref, volume, mount_root):
    return base64.b64encode(read_image(ref, volume, mount_root)).decode("ascii")


def resolve_frames(payload, volume, *, mount_root=None):
    """Resolve at most two independent frames with strict size/hash validation."""
    payload = dict(payload)
    refs = {}
    for field in ("first_frame", "last_frame"):
        ref = payload.pop(field + "_artifact", None)
        if ref is not None:
            refs[field] = image_reference(ref)
    if len(refs) == 1:
        field, ref = next(iter(refs.items()))
        payload[field + "_base64"] = _read_frame(ref, volume, mount_root)
    elif refs and refs["first_frame"] == refs["last_frame"]:
        # Identical path AND digest AND size: verify once and reuse the same
        # encoded bytes. Distinct source paths still validate independently.
        frame = _read_frame(refs["first_frame"], volume, mount_root)
        payload["first_frame_base64"] = payload["last_frame_base64"] = frame
    elif refs:
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = {field: pool.submit(_read_frame, ref, volume, mount_root)
                       for field, ref in refs.items()}
            for field, future in futures.items():
                payload[field + "_base64"] = future.result()
    return payload
