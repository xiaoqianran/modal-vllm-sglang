"""CPU-only OCI import benchmark. Default prints a plan; no registry writes or cache bypass."""
import argparse
import asyncio
import hashlib
import importlib
import importlib.metadata
import json
import os
from pathlib import Path
import re
from time import perf_counter
from uuid import uuid4

SOURCE = ("docker.io/vllm/vllm-omni@sha256:"
          "29d77930a3664fd626c3def37ed2f296be71a1d2b8676ac5421e2f78a3f4805a")
IMMUTABLE = re.compile(r"[a-z0-9][a-z0-9._/-]+@sha256:[a-f0-9]{64}")
TAG = re.compile(r"[a-z0-9][a-z0-9._/-]+:[A-Za-z0-9][A-Za-z0-9_.-]{0,127}")
ESTARGZ_MARKER = "Using estargz to speed up image pull"


def repack_command(target):
    """An explicit *unexecuted* direct-push recipe for an authorized destination."""
    if not TAG.fullmatch(target) or "/" not in target:
        raise ValueError("Provide an explicit fully qualified registry/repository:tag")
    host = target.split("/", 1)[0]
    if not (host in ("docker.io", "gcr.io") or host.endswith((".gcr.io", ".pkg.dev"))
            or re.fullmatch(r"(?:public\.ecr\.aws|[0-9]+\.dkr\.ecr\.[a-z0-9-]+\.amazonaws\.com)", host)):
        raise ValueError("Select a registry documented to support Modal eStargz import")
    return {"dockerfile": f"FROM {SOURCE}\n",
            "argv": ["docker", "buildx", "build", "--platform", "linux/amd64", "--tag", target,
                     "--output", "type=registry,compression=estargz,force-compression=true,oci-mediatypes=true", "-"],
            "warning": "Requires read access to source, redistribution permission, write access, a fresh versioned target tag, and storage/egress budget. "
                       "Pipe dockerfile to buildx stdin only after approval; resolve the new immutable digest and verify TOC."}


def inspect_log(path):
    """Only an observed marker is evidence; absence may mean cache hit or truncated log."""
    raw = path.read_bytes()
    count = raw.decode("utf-8", errors="replace").count(ESTARGZ_MARKER)
    return {"log_sha256": hashlib.sha256(raw).hexdigest(), "estargz_marker_count": count,
            "estargz_import_observed": True if count else None,
            "scope": "marker observed in supplied log only; image identity or speedup not authenticated"}


def smoke():
    start = perf_counter()
    versions = {}
    for module, dist in (("torch", "torch"), ("vllm", "vllm"), ("vllm_omni", "vllm-omni")):
        importlib.import_module(module)
        versions[dist] = importlib.metadata.version(dist)
    return {"packages": versions, "python_import_seconds": perf_counter() - start,
            "gpu_used": False, "model_loaded": False}


async def run(args, modal, receipt, save):
    async with asyncio.timeout(args.timeout):
        if args.existing_id:
            app = modal.App("oci-resolve-" + uuid4().hex[:10])
            async with app.run.aio(environment_name=args.environment):
                receipt["resolve_app_id"] = app.app_id
                save()
                start = perf_counter()
                direct = await modal.Image.from_id.aio(args.existing_id)
                direct = await direct.build.aio(app)
                receipt["existing_id_lookup_s"] = perf_counter() - start
                if direct.object_id != args.existing_id:
                    raise RuntimeError("Unexpected direct image ID")
                start = perf_counter()
                named = modal.Image.from_name(args.named, environment_name=args.environment)
                # SDK 1.7.1 cannot hydrate a not-yet-resolved Image directly.
                # Named lookup's build() resolves existing published content, never imports a registry.
                named = await named.build.aio(app)
                receipt["named_lookup_s"] = perf_counter() - start
                if named.object_id != direct.object_id:
                    raise RuntimeError("Named Image does not resolve to expected immutable ID")
                receipt["image_id"] = direct.object_id
                save()
            receipt["resolve_context_closed"] = True
            save()
        else:
            app = modal.App("oci-import-" + uuid4().hex[:10])
            async with app.run.aio(environment_name=args.environment):
                receipt["build_app_id"] = app.app_id
                save()
                for field in ("first_observed_import_s", "repeat_import_s"):
                    # Fresh handles distinguish server cache reuse from local object reuse.
                    image = modal.Image.from_registry(args.image, platform="linux/amd64",
                                                      secret=modal.Secret.from_name(args.registry_secret)
                                                      if args.registry_secret else None)
                    start = perf_counter()
                    built = await image.build.aio(app)
                    receipt[field] = perf_counter() - start
                    if receipt.get("image_id", built.object_id) != built.object_id:
                        raise RuntimeError("Repeat import returned a different Modal image")
                    receipt["image_id"] = built.object_id
                    save()
            receipt["build_context_closed"] = True
            save()

        # A separate CPU app makes the import/readiness smoke distinct from image building.
        app = modal.App("oci-smoke-" + uuid4().hex[:10])
        image = modal.Image.from_id(receipt["image_id"]).entrypoint([]).env(
            {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"})
        check = app.function(image=image, gpu=None, cpu=1, memory=4096, timeout=90, retries=0,
                             min_containers=0, max_containers=1, scaledown_window=2,
                             block_network=True, serialized=True)(smoke)
        async with app.run.aio(environment_name=args.environment):
            receipt["smoke_app_id"] = app.app_id
            save()
            start = perf_counter()
            call = await check.spawn.aio()
            receipt["smoke_call_id"] = call.object_id
            save()
            try:
                result = await call.get.aio(timeout=90)
            except BaseException:
                await call.cancel.aio(terminate_containers=True)
                raise
            receipt["cpu_ready_rpc_s"] = perf_counter() - start
            receipt["cpu_smoke"] = result
            if any(result["packages"].get(dist) != "0.34.0" for dist in ("vllm", "vllm-omni")):
                raise RuntimeError("Unexpected OCI engine version")
            save()
        receipt["smoke_context_closed"] = True


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", default=SOURCE, help="Digest-pinned original or repacked Omni image")
    parser.add_argument("--existing-id", help="Existing immutable Modal image ID; requires --named")
    parser.add_argument("--named", help="Existing explicit name:tag; must resolve to --existing-id")
    parser.add_argument("--repack-target", help="Generate conversion command only (never pushes)")
    parser.add_argument("--inspect-log", type=Path, help="Read one saved build log; no cloud access")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--profile")
    parser.add_argument("--workspace")
    parser.add_argument("--environment", default="main")
    parser.add_argument("--registry-secret", help="Explicit existing Modal Secret name for private registry")
    parser.add_argument("--output", type=Path, help="New receipt directory")
    parser.add_argument("--timeout", type=int, default=600)
    args = parser.parse_args(argv)
    if not IMMUTABLE.fullmatch(args.image):
        parser.error("Image must be digest-pinned")
    if (bool(args.existing_id) != bool(args.named)
            or (args.existing_id and not re.fullmatch(r"im-[A-Za-z0-9]+", args.existing_id))
            or (args.named and not re.fullmatch(r"[a-z][a-z0-9_-]*:[a-zA-Z0-9_.-]+", args.named))
            or (args.named and args.registry_secret)):
        parser.error("Reuse requires an immutable --existing-id and explicit --named name:tag, not a registry secret")
    if not 30 <= args.timeout <= 1200:
        parser.error("Timeout must be 30..1200 seconds")
    if args.inspect_log or args.repack_target:
        if args.execute or (args.inspect_log and args.repack_target):
            parser.error("Log inspection and repack planning are separate offline operations")
        result = inspect_log(args.inspect_log) if args.inspect_log else repack_command(args.repack_target)
        print(json.dumps(result, indent=2))
        return
    receipt = {"image": None if args.existing_id else args.image, "platform": "linux/amd64", "status": "plan",
               "existing_id": args.existing_id, "named": args.named,
               "existing_id_lookup_s": None, "named_lookup_s": None,
               "first_observed_import_s": None, "repeat_import_s": None, "cpu_ready_rpc_s": None,
               "first_cache_state": "not_applicable" if args.existing_id else "unknown", "estargz_import_observed": None, "gpu_containers": 0,
               "timeouts": {"total_s": args.timeout, "cpu_function_s": 90},
               "notes": "Existing ID/named lookup is not a cold registry import. First observed import may use cached layers. No force build, model downloads, registry writes, or GPU. "
                        "Capture importer logs separately and inspect them offline. CPU smoke may add lightweight entrypoint/env layers; not pure registry import. Context close is not proof of resource stop."}
    if not args.execute:
        print(json.dumps(receipt, indent=2))
        return
    if not args.profile or not args.workspace or not args.output:
        parser.error("--execute requires --profile, --workspace, --output")
    if any(os.getenv(k) for k in ("MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET", "MODAL_SERVER_URL")):
        parser.error("Remove ambient token/server overrides before selecting an explicit profile")
    os.environ.update(MODAL_PROFILE=args.profile, MODAL_ENVIRONMENT=args.environment)
    import modal
    from modal.config import config
    if config.get("force_build") or config.get("ignore_cache"):
        parser.error("Forced image rebuild/cache bypass not allowed")
    if modal.Workspace.from_context().hydrate().name != args.workspace:
        parser.error("Selected workspace does not match --workspace")
    args.output.mkdir(parents=True, exist_ok=False)
    path = args.output / "report.json"
    receipt.update(status="incomplete", workspace=args.workspace, environment=args.environment,
                   modal_sdk=modal.__version__)
    def save():
        staging = path.with_suffix(".tmp")
        staging.write_text(json.dumps(receipt, indent=2, allow_nan=False), encoding="utf-8")
        staging.replace(path)

    save()
    try:
        with modal.enable_output():
            asyncio.run(run(args, modal, receipt, save))
        receipt["status"] = "passed"
    except BaseException as exc:
        receipt["error_type"] = type(exc).__name__
        raise
    finally:
        save()


if __name__ == "__main__":
    main()
