"""Build and verify dependency images separately from model deployments."""
import argparse
import ast
import json
import os
from pathlib import Path
import re
import time
import uuid

from runtime.config.catalog import catalog
from runtime.config.model_spec import ROOT, require_active_deployment, validate
from runtime.serving.versioned_image import dependency_image, recipe_identity, cache_namespace, receipt_local, receipt_remote, read_receipt, MARKER
from runtime.utils.files import read_json
from tools.publish_named_image import VERSIONED_NAME, execute, named_ids, plan


def require_shared_entry(path):
    """Only normal manifest-backed media/LLM entrypoints use this builder."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    allowed = {"runtime.serving.model_runtime": "create_app",
               "runtime.serving.llm_runtime": "create_llm_app"}
    factories = {allowed[n.module] for n in tree.body if isinstance(n, ast.ImportFrom)
                 and n.module in allowed and any(a.name == allowed[n.module] and a.asname is None for a in n.names)}
    calls = [n for n in tree.body if isinstance(n, ast.Assign) and isinstance(n.value, ast.Call)
             and isinstance(n.value.func, ast.Name) and n.value.func.id in factories]
    if len(calls) != 1:
        raise ValueError("Custom model entrypoint; dependency image reuse is not supported")


def model_spec(model, variant):
    row = catalog(model, profile=variant)
    directory = ROOT / "models" / row["directory"]
    spec = validate(read_json(directory / row["manifest"]))
    require_active_deployment(spec)
    require_shared_entry(directory / "app.py")
    return spec


def scope(profile, environment):
    if (not all(re.fullmatch(r"[a-zA-Z0-9_-]+", v) for v in (profile, environment))
            or os.environ.get("MODAL_PROFILE") != profile
            or os.environ.get("MODAL_ENVIRONMENT") != environment
            or any(os.environ.get(k) for k in ("MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET", "MODAL_SERVER_URL"))):
        raise ValueError("Select matching explicit MODAL_PROFILE/MODAL_ENVIRONMENT; no credential overrides")


def build_plan(spec, *, profile, environment, name=None, cache_volume=None):
    identity = recipe_identity(spec)
    name = name or f"engine-{identity[:20]}:v1"
    if not VERSIONED_NAME.fullmatch(name):
        raise ValueError("Choose a private unique versioned image name")
    if not all(re.fullmatch(r"[a-zA-Z0-9_-]+", v) for v in (profile, environment)):
        raise ValueError("Explicit Modal profile and environment required")
    if cache_volume and (not re.fullmatch(r"compiler-cache-[a-z0-9-]{1,42}", cache_volume)
                         or not spec.get("build_commands")):
        raise ValueError("Use a dedicated existing compiler-cache-* Volume and explicit CPU build commands")
    return dict(schema=1, status="plan", recipe_id=identity, name=name,
                profile=profile, environment=environment, cache_volume=cache_volume,
                cache_namespace=cache_namespace(spec, identity) if cache_volume else None,
                private=True, gpu=False)


def build(spec, request, output):
    """Explicit CPU build and verified immutable tag receipt; no model deployment."""
    scope(request["profile"], request["environment"])
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    if named_ids(request):
        raise RuntimeError("Versioned image name already exists; choose a new unique name")
    import modal
    volume = None
    if request["cache_volume"]:
        volume = modal.Volume.from_name(request["cache_volume"], create_if_missing=False, version=2,
                                        environment_name=request["environment"])
    image = dependency_image(spec, cache_volume=volume)
    app = modal.App("dependency-image-" + uuid.uuid4().hex[:16])
    started = time.perf_counter()
    with modal.enable_output(), app.run(environment_name=request["environment"]):
        image.build(app)
        app_id = app.app_id
        image_id = image.object_id
        # Read the marker from the immutable Image itself, not from the source tree.
        probe = modal.Sandbox.create("cat", MARKER, app=app, image=modal.Image.from_id(image_id),
                                     cpu=0.25, memory=128, timeout=60, block_network=True)
        try:
            marker = probe.stdout.read().strip()
            probe.wait()
            if probe.poll() != 0 or marker != request["recipe_id"]:
                raise RuntimeError("Dependency image marker readback failed")
        finally:
            probe.terminate(wait=True)
    elapsed = time.perf_counter() - started
    published = execute(plan(image_id, request["name"], request["profile"], request["environment"]))
    published["publish_rebuild"] = published.pop("rebuild")
    published["publish_bytes_uploaded"] = published.pop("bytes_uploaded")
    receipt = {**request, **published, "schema": 1, "build_app_id": app_id,
               "build_seconds": round(elapsed, 3), "marker_verified": True}
    receipt_local(spec, receipt)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(receipt, stream, indent=2)
        stream.write("\n")
    return receipt


def register(sub):
    parser = sub.add_parser("image", help="Plan, build or verify a reusable dependency image")
    actions = parser.add_subparsers(dest="image_action", required=True)
    for action in ("plan", "build", "verify"):
        p = actions.add_parser(action)
        p.add_argument("model")
        p.add_argument("--profile", help="Model engine variant")
        if action == "verify":
            p.add_argument("--receipt", required=True)
        else:
            p.add_argument("--modal-profile", required=True)
            p.add_argument("--environment", required=True)
            p.add_argument("--name")
            p.add_argument("--cache-volume", help="Existing dedicated compiler-cache-* Volume; serialize writers")
            if action == "build":
                p.add_argument("--output", required=True)
                p.add_argument("--execute", action="store_true", help="Explicitly authorize CPU build and private publish")


def dispatch(args):
    spec = model_spec(args.model, args.profile)
    if args.image_action == "verify":
        receipt = read_receipt(args.receipt)
        source = receipt_remote(spec, receipt)
        result = {"status": "verified", "image_source": source, "recipe_id": receipt["recipe_id"]}
    else:
        result = build_plan(spec, profile=args.modal_profile, environment=args.environment,
                            name=args.name, cache_volume=args.cache_volume)
        if args.image_action == "build" and args.execute:
            result = build(spec, result, args.output)
    print(json.dumps(result, indent=2))
