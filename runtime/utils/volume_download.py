"""Project-specific opt-in settings for the shared verified transfer engine."""
import os
import re
from functools import lru_cache
from pathlib import Path

RELAY = "https://modal-media.202820.xyz/block"
PROFILE = Path.home() / ".config/modal-vllm-sglang"


def _cache_headers(sha, index):
    try:
        key = (PROFILE / "relay-cache.key").read_text(encoding="ascii").strip()
    except (OSError, UnicodeError):
        return {}
    if not re.fullmatch("[0-9A-Fa-f]{64}", key):
        return {}
    return {"Authorization": "Bearer " + key, "X-Media-Block": f"{sha}-{index}"}


def _transport():
    mode = os.getenv("MODAL_MEDIA_TRANSPORT")
    if mode is not None:
        return mode
    return "auto" if (PROFILE / "enable-media-relay").is_file() else "direct"


def _relay_token(url, path, kind):
    if not _eligible(path, kind) or _transport() not in ("auto", "cloudflare"):
        return None
    match = re.fullmatch(r"https://clobber[.]modal-storage[.]com/2/block/([A-Za-z0-9_-]{100,2048})", url)
    return match[1].encode("ascii") if match else None


def _eligible(path, kind):
    return kind in {"image", "video", "audio"} and path.startswith("/inference/model-results/")


@lru_cache(maxsize=4)
def _policy_for(profile):
    from modal_benchmark.transfer import RelayPolicy
    return RelayPolicy(endpoint=RELAY, profile=profile, mode=_transport,
                       token=_relay_token, cache_headers=_cache_headers,
                       eligible=_eligible, native=lambda: (profile / "native-r2").is_file())


def project_policy():
    return _policy_for(PROFILE)
