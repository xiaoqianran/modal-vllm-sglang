"""Immutable Modal base references; tags are resolved outside deployment."""
import re

IMAGE_ID = re.compile(r"im-[A-Za-z0-9]{1,64}")


def modal_image_id(source):
    """Return an immutable Modal ID, or None for existing OCI/native recipes."""
    if not source.startswith("modal:"):
        return None
    image_id = source.removeprefix("modal:")
    if not IMAGE_ID.fullmatch(image_id):
        raise ValueError("Modal image must be pinned as modal:im-<id>; mutable tags are not allowed")
    return image_id
