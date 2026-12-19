"""Read aliases from a verified historical HF cutover; never redirect writes."""
from functools import lru_cache
import json
import time
from urllib.request import urlopen
from urllib.parse import urlsplit

from runtime.archive.huggingface import public_url

ALIAS_PATH = "migration-aliases.json"


@lru_cache(maxsize=16)
def _load(bucket, window):
    try:
        with urlopen(public_url(bucket, ALIAS_PATH), timeout=5) as response:
            data = response.read(8 * 1024 * 1024 + 1)
        if len(data) > 8 * 1024 * 1024:
            return {"paths": {}, "works": {}}
        value = json.loads(data)
        if value.get("schema") == "hf-daily-aliases-v1" and value.get("bucket") == bucket:
            return value
    except (OSError, ValueError, TypeError, AttributeError):
        pass
    return {"paths": {}, "works": {}}


def aliases(bucket):
    return _load(bucket, int(time.monotonic() // 30))


def canonical_work(bucket, identity):
    from runtime.archive.works import validate_work_id
    identity = validate_work_id(identity)
    target = aliases(bucket).get("works", {}).get(identity, identity)
    return validate_work_id(target)


def resolve_url(url):
    if not isinstance(url, str) or not url.startswith("https://huggingface.co/buckets/"):
        return url
    path = urlsplit(url).path
    parts = path.split("/", 5)
    if len(parts) != 6 or parts[4] != "resolve":
        return url
    bucket = "/".join(parts[2:4])
    if parts[5].split("/", 1)[0] not in {"works", "assets", "projects", "previews", "thumbnails"}:
        return url
    target = aliases(bucket).get("paths", {}).get(parts[5])
    if target:
        return public_url(bucket, target)
    return url


def rewrite_urls(value):
    """Presentation-only transformation; immutable receipts retain original bytes."""
    if isinstance(value, dict):
        return {k: rewrite_urls(v) for k, v in value.items()}
    if isinstance(value, list):
        return [rewrite_urls(v) for v in value]
    return resolve_url(value)
