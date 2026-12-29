"""Dependency-image receipts: opt in to one immutable, verified Modal Image."""
import hashlib
import json
import os
from pathlib import Path
import re
from importlib.metadata import version

from runtime.config.image_source import modal_image_id

ROOT = Path(__file__).resolve().parent
RECEIPT_ENV = "MODEL_DEPENDENCY_IMAGE_RECEIPT"
RECIPE_FIELDS = ("image", "python_version", "uv_packages", "apt_packages",
                 "build_commands", "uv_torch_backend", "uv_extra_index_url",
                 "uv_only_binary", "uv_requirements")
MARKER = "/opt/modal-dependency-recipe.sha256"


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                    allow_nan=False).encode()).hexdigest()


def file_digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def recipe_identity(spec):
    """Recipe identity, not the digest of the resulting container filesystem."""
    base = spec["image"]
    if base == "debian_slim":
        if not spec.get("python_version"):
            raise ValueError("Versioned Debian recipe requires an explicit Python minor")
    elif modal_image_id(base) is None and not re.search(r"@sha256:[a-f0-9]{64}$", base):
        raise ValueError("Versioned OCI recipe requires a digest, not a mutable tag")
    lock = spec.get("uv_requirements")
    lock_hash = None
    if lock:
        if not re.fullmatch(r"[a-z0-9][a-z0-9_.-]*\.txt", lock):
            raise ValueError("Invalid engine lock")
        lock_hash = file_digest(ROOT / "locks" / lock)
    return digest({
        "schema": 1, "platform": "linux/amd64", "modal_sdk": version("modal"),
        "gpu_target": spec.get("gpu"),
        "builder_sha256": file_digest(ROOT / "modal_setup.py"),
        "identity_code_sha256": file_digest(Path(__file__)),
        "recipe": {key: spec.get(key) for key in RECIPE_FIELDS},
        "lock_sha256": lock_hash,
    })


def cache_namespace(spec, recipe_id):
    """Build cache conservatively isolated from runtime GPU kernel caches."""
    if not re.fullmatch(r"[a-f0-9]{64}", recipe_id):
        raise ValueError("Invalid recipe identity")
    return digest({"recipe": recipe_id, "gpu_target": spec.get("gpu"), "schema": 1})


def dependency_image(spec, *, cache_volume=None):
    """Build only dependencies. No model weights, local application files or GPU."""
    from runtime.serving.modal_setup import runtime_image

    recipe = recipe_identity(spec)
    cache = None
    if cache_volume is not None:
        cache = (cache_volume, cache_namespace(spec, recipe))
    fields = dict(commands=spec.get("build_commands", ()),
                  uv_packages=spec.get("uv_packages", ()),
                  apt_packages=spec.get("apt_packages", ()),
                  python_version=spec.get("python_version"),
                  uv_torch_backend=spec.get("uv_torch_backend"),
                  uv_extra_index_url=spec.get("uv_extra_index_url"),
                  uv_only_binary=spec.get("uv_only_binary", False),
                  uv_requirements=spec.get("uv_requirements"))
    image = runtime_image(spec["image"], env={}, attach_runtime_source=False,
                          build_command_cache=cache, **fields)
    return image.run_commands(f"mkdir -p /opt && printf '%s\\n' {recipe} > {MARKER}")


def receipt_local(spec, receipt):
    """Validate a receipt against the exact current dependency recipe."""
    from tools.publish_named_image import plan

    if not isinstance(receipt, dict) or receipt.get("schema") != 1 or receipt.get("status") != "verified" or receipt.get("marker_verified") is not True:
        raise ValueError("Expected a verified dependency image receipt")
    if receipt.get("recipe_id") != recipe_identity(spec):
        raise ValueError("Dependency recipe has changed; prepare a new image")
    if any(not isinstance(receipt.get(k), str) for k in ("image_id", "name", "profile", "environment")):
        raise ValueError("Invalid image receipt identity fields")
    request = plan(receipt.get("image_id", ""), receipt.get("name", ""),
                   receipt.get("profile", ""), receipt.get("environment", ""))
    if receipt.get("image_source") != request["image_source"]:
        raise ValueError("Receipt image identity mismatch")
    return request


def receipt_remote(spec, receipt):
    """Fail closed on missing scope/tag; never silently rebuild a large image."""
    from tools.publish_named_image import execute

    request = receipt_local(spec, receipt)
    execute(request, verify_only=True)
    return request["image_source"]


def read_receipt(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))
