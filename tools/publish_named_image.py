"""Privately retain a built Modal image under a new versioned name; plan by default."""
import argparse
import json
import os
import re
import subprocess
import sys
from time import perf_counter

from runtime.config.image_source import IMAGE_ID

VERSIONED_NAME = re.compile(r"[a-z][a-z0-9-]{0,56}:v[0-9][a-z0-9.-]{0,30}")


def plan(image_id, name, profile, environment):
    if not IMAGE_ID.fullmatch(image_id):
        raise ValueError("Expected an existing immutable im-<id> (not a registry reference)")
    if not VERSIONED_NAME.fullmatch(name):
        raise ValueError("Supply a unique local versioned name, e.g. engine-20261227-a1b2:v1")
    if not all(re.fullmatch(r"[a-zA-Z0-9_-]+", v) for v in (profile, environment)):
        raise ValueError("Use an explicit local Modal profile and environment")
    return dict(name=name, image_id=image_id, image_source="modal:" + image_id,
                profile=profile, environment=environment, private=True,
                status="plan", rebuild=False, bytes_uploaded=0)


def named_ids(request):
    # SDK 1.7.1 Images cannot hydrate on demand; use the supported CLI for
    # read-only tag listings instead of building an ephemeral app for lookup.
    name = request["name"]
    result = subprocess.check_output(
        [sys.executable, "-m", "modal", "image", "names", "list", "--json",
         "--profile", request["profile"], "--env", request["environment"]],
        timeout=30, text=True)
    rows = json.loads(result)
    if not isinstance(rows, list) or any(
        not isinstance(row, dict) or not isinstance(row.get("tag"), str)
        or not isinstance(row.get("image_id"), str) for row in rows):
        raise RuntimeError("Unexpected Modal named-image listing; refusing to publish")
    exact = {name, request["environment"] + "/" + name}
    return [row["image_id"] for row in rows if row["tag"] in exact]


def execute(request, *, verify_only=False):
    if (os.environ.get("MODAL_PROFILE") != request["profile"]
            or os.environ.get("MODAL_ENVIRONMENT") != request["environment"]
            or any(os.environ.get(k) for k in ("MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET", "MODAL_SERVER_URL"))):
        raise ValueError("Select matching MODAL_PROFILE/MODAL_ENVIRONMENT without token or server overrides")
    start = perf_counter()
    existing = named_ids(request)
    elapsed = perf_counter() - start
    if verify_only:
        if existing != [request["image_id"]]:
            raise RuntimeError("Named image is absent or does not resolve to requested immutable ID")
        return {**request, "status": "verified", "lookup_s": elapsed}
    if existing:
        raise RuntimeError("Named image already exists; choose a new version, never overwrite")
    import modal
    start = perf_counter()
    # Image.from_id exposes the known object ID. publish() sends only the ID
    # and private tag; it does not pull/build or upload a registry image.
    modal.Image.from_id(request["image_id"]).publish(
        request["name"], environment_name=request["environment"])
    publish_s = perf_counter() - start
    start = perf_counter()
    verified = named_ids(request)
    verify_s = perf_counter() - start
    if verified != [request["image_id"]]:
        raise RuntimeError("Publish attempted, but tag readback differs; inspect the requested name, do not retry")
    return {**request, "status": "verified", "preflight_s": elapsed,
            "publish_s": publish_s, "lookup_s": verify_s}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image_id")
    parser.add_argument("--name", required=True)
    parser.add_argument("--profile", required=True)
    parser.add_argument("--environment", required=True)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--execute", action="store_true", help="Publish a NEW private named image")
    action.add_argument("--verify", action="store_true", help="Read-only exact name/ID verification")
    args = parser.parse_args(argv)
    try:
        request = plan(args.image_id, args.name, args.profile, args.environment)
        if args.execute or args.verify:
            request = execute(request, verify_only=args.verify)
        print(json.dumps(request, indent=2))
    except (ValueError, OSError, RuntimeError, subprocess.SubprocessError) as error:
        parser.exit(2, str(error) + "\n")


if __name__ == "__main__":
    main()
