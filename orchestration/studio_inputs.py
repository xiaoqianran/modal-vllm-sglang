"""Reuse archived native image originals as content-verified workflow inputs."""
import hashlib
from pathlib import PurePosixPath
from urllib.request import Request, urlopen

from runtime.archive.huggingface import public_url
from runtime.archive.works import media_path, validate_work_id
from runtime.tasks.artifacts import IMAGE_FIELDS, image_limit, image_reference
from runtime.serving.preview_batch import prepare_original, stage_bytes
from runtime.utils.media import image_format


def prepare_work_input(bucket, identity, asset, field, volume, *, opener=urlopen):
    identity = validate_work_id(identity)
    if field not in IMAGE_FIELDS or asset.get("kind") != "image":
        raise ValueError("Expected an image original and supported input field")
    parts = asset.get("id", "").split("/")
    if len(parts) != 3 or parts[0] != identity:
        raise ValueError("Invalid work asset identity")
    _, step, item = parts
    path = media_path({"id": identity, "item": item, "step": step},
                      PurePosixPath(asset["name"]).suffix)
    url = public_url(bucket, path)
    if asset.get("url") != url or path.endswith(".mp4"):
        raise ValueError("Asset is not the canonical work original")
    size = asset.get("bytes")
    limit = image_limit(field)
    if type(size) is not int or not 0 < size <= limit:
        raise ValueError(f"Original exceeds the {limit // (1024 * 1024)} MiB input limit")

    known = asset.get("artifact")
    if known is not None:
        ref = image_reference(known, max_bytes=limit)
        if ref["size"] != size:
            raise ValueError("Original receipt size differs from archived file")
        result = prepare_original(volume, None, {**ref, "hf": {
            "bucket": bucket, "path": path, "size": size, "sha256": ref["sha256"]}},
            opener=opener)
        if result["source"] == "missing":
            raise FileNotFoundError("Archived original unavailable")
        return {"artifact": result["artifact"], "source": result["source"]}

    # With no local receipt, freeze the exact published archive bytes as the
    # new input identity. Xet object hashes are not interpreted as SHA-256.
    data = bytearray()
    digest = hashlib.sha256()
    with opener(Request(url, headers={"Accept-Encoding": "identity"}), timeout=60) as response:
        if response.status != 200:
            raise RuntimeError("Expected complete HF original response")
        while True:
            chunk = response.read(1024 * 1024)
            if not chunk:
                break
            if len(data) + len(chunk) > size:
                raise ValueError("Archived original exceeds declared size")
            digest.update(chunk)
            data.extend(chunk)
    if len(data) != size:
        raise ValueError("Archived original size changed")
    suffix, _ = image_format(data)
    if PurePosixPath(path).suffix != suffix:
        raise ValueError("Archived original format differs from its extension")
    # Check actual image decoding before staging a historical file.
    import io
    from PIL import Image
    try:
        with Image.open(io.BytesIO(data)) as image:
            if image.width * image.height > 40_000_000:
                raise ValueError("Archived image exceeds 40 megapixels")
            image.verify()
        with Image.open(io.BytesIO(data)) as image:
            image.load()
    except (OSError, Image.DecompressionBombError) as exc:
        raise ValueError("Invalid archived image content") from exc
    sha = digest.hexdigest()
    ref = {"path": "workflow-inputs/preview-originals/" + sha, "sha256": sha, "size": size}
    return {"artifact": stage_bytes(volume, ref, bytes(data)), "source": "hf"}
