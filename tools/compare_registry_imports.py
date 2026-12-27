"""CPU-only OCI import benchmark. Default prints a plan; no registry writes or cache bypass."""
import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path
import re
import sys
from time import perf_counter
from uuid import uuid4

from tools.registry_import_smoke import smoke
from tools.representative_image_recipes import MANIFEST, AUDIT_MARKER, audit_command, image_for_recipe, load_recipe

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
    decoded = raw.decode("utf-8", errors="replace")
    count = decoded.count(ESTARGZ_MARKER)
    audits = []
    for line in decoded.splitlines():
        if line.strip().startswith(AUDIT_MARKER):
            try:
                audit = json.loads(line.strip().removeprefix(AUDIT_MARKER))
            except ValueError:
                continue
            if audit not in audits:
                audits.append(audit)
    return {"log_sha256": hashlib.sha256(raw).hexdigest(), "estargz_marker_count": count,
            "package_audits": audits,
            "estargz_import_observed": True if count else None,
            "scope": "marker observed in supplied log only; image identity or speedup not authenticated"}


def configure_console():
    """Modal/Rich prints Unicode progress symbols even on Windows GBK terminals."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="backslashreplace")


async def run_package_audit(modal, app, recipe, receipt, save):
    command = audit_command(recipe)
    receipt["package_audit_command_sha256"] = hashlib.sha256(command.encode()).hexdigest()
    save()
    start = perf_counter()
    audited = await modal.Image.from_id(receipt["image_id"]).run_commands(command).build.aio(app)
    receipt.update(package_audit_build_s=perf_counter() - start,
                   package_audit_image_id=audited.object_id,
                   package_audit_status="completed_or_cached")
    save()


async def run(args, modal, receipt, save):
    async with asyncio.timeout(args.timeout):
        audit_existing_id = getattr(args, "audit_existing_id", None)
        if audit_existing_id:
            receipt["build_app_name"] = "oci-audit-" + uuid4().hex[:10]
            save()
            app = modal.App(receipt["build_app_name"])
            async with app.run.aio(environment_name=args.environment):
                receipt["build_app_id"] = app.app_id
                save()
                start = perf_counter()
                existing = await modal.Image.from_id(audit_existing_id).build.aio(app)
                receipt["existing_id_lookup_s"] = perf_counter() - start
                if existing.object_id != audit_existing_id:
                    raise RuntimeError("Audit must use the exact existing built image ID")
                receipt["image_id"] = existing.object_id
                save()
                await run_package_audit(modal, app, args.recipe, receipt, save)
            receipt["build_context_closed"] = True
            save()
            return
        if args.existing_id:
            receipt["resolve_app_name"] = "oci-resolve-" + uuid4().hex[:10]
            save()
            app = modal.App(receipt["resolve_app_name"])
            async with app.run.aio(environment_name=args.environment):
                receipt["resolve_app_id"] = app.app_id
                save()
                start = perf_counter()
                direct = modal.Image.from_id(args.existing_id)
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
            receipt["build_app_name"] = "oci-import-" + uuid4().hex[:10]
            save()
            app = modal.App(receipt["build_app_name"])
            async with app.run.aio(environment_name=args.environment):
                receipt["build_app_id"] = app.app_id
                save()
                recipe = getattr(args, "recipe", None)
                fields = ("first_observed_build_s", "repeat_build_s") if recipe else (
                    "first_observed_import_s", "repeat_import_s")
                for field in fields:
                    # Fresh handles distinguish server cache reuse from local object reuse.
                    image = (image_for_recipe(recipe) if recipe else
                             modal.Image.from_registry(args.image, platform="linux/amd64",
                                 secret=modal.Secret.from_name(args.registry_secret)
                                 if args.registry_secret else None))
                    start = perf_counter()
                    built = await image.build.aio(app)
                    receipt[field] = perf_counter() - start
                    if receipt.get("image_id", built.object_id) != built.object_id:
                        raise RuntimeError("Repeat import returned a different Modal image")
                    receipt["image_id"] = built.object_id
                    save()
                if args.check_id_reuse:
                    start = perf_counter()
                    existing = await modal.Image.from_id(receipt["image_id"]).build.aio(app)
                    receipt["existing_id_lookup_s"] = perf_counter() - start
                    if existing.object_id != receipt["image_id"]:
                        raise RuntimeError("Immutable image ID lookup returned a different image")
                    save()
                if recipe:
                    await run_package_audit(modal, app, recipe, receipt, save)
            receipt["build_context_closed"] = True
            save()

        if args.import_only:
            return  # No CPU function or engine-specific imports for arbitrary trusted images.

        # A separate CPU app makes the import/readiness smoke distinct from image building.
        receipt["smoke_app_name"] = "oci-smoke-" + uuid4().hex[:10]
        save()
        app = modal.App(receipt["smoke_app_name"])
        image = modal.Image.from_id(receipt["image_id"]).entrypoint([]).env(
            {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}).add_local_python_source(
                smoke.__module__, copy=False)
        check = app.function(image=image, gpu=None, cpu=1, memory=4096, timeout=90, retries=0,
                             min_containers=0, max_containers=1, scaledown_window=2,
                             block_network=True, serialized=False)(smoke)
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
    parser.add_argument("--image", default=SOURCE, help="Digest-pinned OCI image (Omni 0.34 for smoke mode)")
    parser.add_argument("--build-recipe", help="Tracked representative CPU build recipe; requires --import-only")
    parser.add_argument("--audit-existing-id", help="Audit a previously built exact image ID without recreating its base")
    parser.add_argument("--import-only", action="store_true", help="Measure only image import/resolution; no CPU function or model")
    parser.add_argument("--check-id-reuse", action="store_true", help="Also resolve the just-imported immutable ID; use with --import-only")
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
    args.recipe = None
    if args.build_recipe:
        if not args.import_only or args.existing_id or args.named or args.registry_secret or args.image != SOURCE:
            parser.error("--build-recipe selects a tracked recipe; use --import-only without registry/reuse overrides")
        try:
            args.recipe = load_recipe(args.build_recipe)
        except ValueError as error:
            parser.error(str(error))
    if not IMMUTABLE.fullmatch(args.image):
        parser.error("Image must be digest-pinned")
    if (bool(args.existing_id) != bool(args.named)
            or (args.existing_id and not re.fullmatch(r"im-[A-Za-z0-9]+", args.existing_id))
            or (args.named and not re.fullmatch(r"[a-z][a-z0-9_-]*:[a-zA-Z0-9_.-]+", args.named))
            or (args.named and args.registry_secret)):
        parser.error("Reuse requires an immutable --existing-id and explicit --named name:tag, not a registry secret")
    if args.audit_existing_id and (not args.recipe or args.check_id_reuse or not re.fullmatch(r"im-[A-Za-z0-9]+", args.audit_existing_id)):
        parser.error("--audit-existing-id requires a tracked --build-recipe and an immutable ID, without --check-id-reuse")
    if args.check_id_reuse and (not args.import_only or args.existing_id):
        parser.error("--check-id-reuse requires a new OCI --import-only run")
    if not 30 <= args.timeout <= 1200:
        parser.error("Timeout must be 30..1200 seconds")
    if args.inspect_log or args.repack_target:
        if args.execute or args.import_only or args.check_id_reuse or args.build_recipe or (args.inspect_log and args.repack_target):
            parser.error("Log inspection and repack planning are separate offline operations")
        result = inspect_log(args.inspect_log) if args.inspect_log else repack_command(args.repack_target)
        print(json.dumps(result, indent=2))
        return
    receipt = {"image": args.recipe["image"] if args.recipe else None if args.existing_id else args.image,
               "platform": "linux/amd64", "status": "plan",
               "build_recipe": args.build_recipe, "recipe": args.recipe,
               "audit_existing_id": args.audit_existing_id,
               "existing_id": args.existing_id, "named": args.named,
               "import_only": args.import_only, "check_id_reuse": args.check_id_reuse,
               "existing_id_lookup_s": None, "named_lookup_s": None,
               "first_observed_import_s": None, "repeat_import_s": None, "cpu_ready_rpc_s": None,
               "first_observed_build_s": None, "repeat_build_s": None,
               "package_audit_build_s": None, "package_audit_status": None,
               "first_cache_state": "not_applicable" if args.existing_id or args.audit_existing_id else "unknown", "estargz_import_observed": None, "gpu_containers": 0,
               "timeouts": {"total_s": args.timeout, "cpu_function_s": None if args.import_only else 90},
               "notes": "Existing ID/named lookup is not a cold registry import. First observed import may use cached layers. No force build, model downloads, registry writes, or GPU. "
                        "Capture importer logs separately and inspect them offline. CPU smoke may add lightweight entrypoint/env layers; not pure registry import. "
                        "Import-only performs no CPU function; representative recipes add a CPU build-layer package/import audit, not GPU ABI or model validation. "
                        "Context close is not proof of resource stop."}
    if not args.execute:
        print(json.dumps(receipt, indent=2))
        return
    if not args.profile or not args.workspace or not args.output:
        parser.error("--execute requires --profile, --workspace, --output")
    if any(os.getenv(k) for k in ("MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET", "MODAL_SERVER_URL")):
        parser.error("Remove ambient token/server overrides before selecting an explicit profile")
    os.environ.update(MODAL_PROFILE=args.profile, MODAL_ENVIRONMENT=args.environment)
    configure_console()
    import modal
    from modal.config import config
    if config.get("force_build") or config.get("ignore_cache"):
        parser.error("Forced image rebuild/cache bypass not allowed")
    if modal.Workspace.from_context().hydrate().name != args.workspace:
        parser.error("Selected workspace does not match --workspace")
    if args.recipe:
        import subprocess
        root = MANIFEST.parent.parent
        if subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=all", "--",
                                     "benchmarks/representative_cpu_recipes.json", "runtime", "tools"], cwd=root).strip():
            parser.error("Run the tracked representative recipe from a clean committed checkout")
        receipt["source_commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
        receipt["recipe_manifest_sha256"] = hashlib.sha256(MANIFEST.read_bytes()).hexdigest()
        lock = args.recipe.get("uv_requirements")
        receipt["requirements_lock_sha256"] = (hashlib.sha256((root / "runtime/serving/locks" / lock).read_bytes()).hexdigest()
                                                 if lock else None)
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
