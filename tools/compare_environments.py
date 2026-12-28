"""Compare image *recipes* with fixed inference, not different engines. Offline by default."""
import argparse
import asyncio
import json
import os
from pathlib import Path
import re
import subprocess
from time import perf_counter
from uuid import uuid4

from runtime.config.model_spec import ROOT, validate
from runtime.tasks.task_identity import intent_digest
from runtime.utils.files import atomic_json, read_json, sha256_file
from tools.compare_image_profiles import PROMPTS, inspect_image

PILOT = ROOT / "models/image-006-flux-3-image-klein-vllm/model.json"
OCI = "vllm/vllm-omni@sha256:29d77930a3664fd626c3def37ed2f296be71a1d2b8676ac5421e2f78a3f4805a"
SCOPE = "sdk_spawn_to_durable_receipt_excluding_download"
# Wall deadline applies to the complete run; no retries, scale-to-zero, one GPU.
WALL_LIMIT, GPU_PHASE_LIMIT, STOP_LIMIT = 1200, 540, 30
CASES = [dict(id=id_, operation="t2i", prompt=PROMPTS["025"], seed=42,
              params={"size": "1024x1024", "num_inference_steps": 16})
         for id_ in ("first", "warm-1", "warm-2", "warm-3")]


def plan(arm, experiment, region, snapshot_base=None):
    if not re.fullmatch("[a-z][a-z0-9-]{0,31}", experiment):
        raise ValueError("experiment must be a short lowercase identifier")
    if not re.fullmatch("[a-z0-9]+(?:-[a-z0-9]+)+", region):
        raise ValueError("Use one explicit Modal region, not automatic placement")
    if (arm == "D") != bool(snapshot_base) or snapshot_base not in (None, "A", "B", "C"):
        raise ValueError("D requires --snapshot-base A, B or C from a measured run")
    source = validate(read_json(PILOT))
    base = snapshot_base or arm
    spec = dict(source)
    if base == "A":
        # The official OCI ships its own CUDA libraries and cuDNN overlay;
        # do not install the wheel recipe over it or overwrite its runtime search paths.
        for key in ("python_version", "apt_packages", "uv_packages", "uv_torch_backend",
                    "uv_requirements", "uv_only_binary", "build_commands", "env"):
            spec.pop(key, None)
        spec["image"] = OCI
    identity_keys = ("model", "revision", "gpu", "memory", "cpu", "command", "defaults", "cache")
    workload = {k: source[k] for k in identity_keys}
    workload.update(region=region, cases=CASES, engine_versions={"vllm": "0.34.0", "vllm-omni": "0.34.0"},
                    max_containers=1, max_inputs=1)
    lock = source["uv_requirements"]
    recipe = {k: spec[k] for k in ("image", "build_commands", "apt_packages", "python_version",
              "uv_packages", "uv_torch_backend", "uv_extra_index_url", "uv_only_binary", "env") if k in spec}
    recipe["lock_sha256"] = None if base == "A" else sha256_file(ROOT / "runtime/serving/locks" / lock)
    recipe.update(persistent=base == "C", snapshot=arm == "D")
    return spec, dict(arm=arm, experiment=experiment, workload=workload, workload_id=intent_digest(workload),
                      recipe=recipe, recipe_id=intent_digest(recipe), measurement_scope=SCOPE,
                      snapshot_base=snapshot_base, status="plan", cloud_calls=0,
                      live_supported=arm != "D", max_gpu_containers=1, requests_per_run=len(CASES),
                      wall_limit_s=WALL_LIMIT, gpu_phase_limit_s=GPU_PHASE_LIMIT,
                      notes="First observed deploy may reuse Modal layers; SDK latency includes publication. "
                            "No authoritative billing, weights, JIT or platform startup data inferred.")


def prime_info(receipt, plan_):
    if receipt is None:
        return uuid4().hex, None
    if not isinstance(receipt, dict) or not receipt:
        raise ValueError("Invalid primer receipt")
    if plan_["arm"] != "C" or receipt.get("status") != "passed" or receipt.get("arm") != "C":
        raise ValueError("Only a successful C primer can be reused by C")
    if any(receipt.get(k) != plan_[k] for k in ("experiment", "recipe_id", "workload_id")):
        raise ValueError("Primer does not match this experiment, recipe and workload")
    obs = receipt.get("environment_observation", {})
    if (receipt.get("compile_cache_state") != "empty" or obs.get("cache_has_files") is not True
        or not receipt.get("compiler_sample") or not receipt.get("container_id") or not re.fullmatch("[0-9a-f]{32}", obs.get("cache_id", ""))
        or not re.fullmatch("[0-9a-f]{64}", obs.get("runtime_fingerprint", ""))):
        raise ValueError("Missing proof that a different empty-cache container populated the cache")
    return obs["cache_id"], obs["runtime_fingerprint"]


async def execute(spec, receipt, out, prior, region, env_name):
    import modal
    from runtime.config.storage import runtime_volume_name
    from runtime.serving.model_runtime import create_app
    from runtime.tasks.artifacts import read_image
    from runtime.tasks.job_client import remote_cache_fingerprint
    from runtime.tasks.task_spec import result_prefix

    cache_id, identity = prime_info(prior, receipt)
    if prior and prior.get("target") != receipt["target"]:
        raise ValueError("Primer target does not match profile/environment/volume")
    name = "envbench-" + uuid4().hex
    spec = validate({**spec, "app_name": name, "memory_snapshot": "off", "min_containers": 0,
                     "max_containers": 1, "target_inputs": 1, "max_inputs": 1, "buffer_containers": 0,
                     "startup_timeout": GPU_PHASE_LIMIT, "timeout": GPU_PHASE_LIMIT, "scaledown_window": 15,
                     "environment_benchmark": dict(cache_id=cache_id, expected_identity=identity,
                         recipe_id=receipt["recipe_id"], region=region, persistent=receipt["arm"] == "C",
                         sample=prior["compiler_sample"] if prior else None)})
    out.mkdir(parents=True, exist_ok=False)
    path = out / "model.json"
    atomic_json(path, spec)
    app, _ = create_app(path)
    volume = modal.Volume.from_name(runtime_volume_name(), environment_name=env_name, version=2)
    metrics = dict(first_deploy_s=None, repeat_deploy_s=None, container_startup_s=None,
                   weights_s=None, jit_s=None, first_infer_s=None, warm_infer_s=[], billed_gpu_s=None)
    receipt.pop("cloud_calls", None)
    receipt.update(status="incomplete", app_name=name, attempt_ids=[], metrics=metrics, results=[],
                   metric_sources={}, scope_note="No production endpoint. Build cache state unknown.",
                   cleanup="not_started")
    save = lambda: atomic_json(out / "report.json", receipt)
    save()
    deploying = False

    async def call(method, *args):
        future = await method.spawn.aio(*args)
        receipt["attempt_ids"].append(future.object_id)
        save()
        return await future.get.aio()  # outer deadline; finally stops this owned App

    try:
        async with asyncio.timeout(WALL_LIMIT):
            fingerprint = await asyncio.to_thread(remote_cache_fingerprint, spec, volume)
            if prior and fingerprint != prior.get("cache_fingerprint"):
                raise ValueError("Primed receipt model-cache fingerprint changed")
            receipt.update(cache_fingerprint=fingerprint)
            try:
                await modal.App.lookup.aio(name, environment_name=env_name)
            except modal.exception.NotFoundError:
                pass
            else:
                raise RuntimeError("Generated app name already exists; refusing to touch it")
            deploying = True
            for label in ("first_deploy_s", "repeat_deploy_s"):
                start = perf_counter()
                await app.deploy.aio(environment_name=env_name)
                metrics[label] = perf_counter() - start
                if receipt.get("app_id", app.app_id) != app.app_id:
                    raise RuntimeError("Repeated deploy changed app identity")
                receipt.update(app_id=app.app_id)
                receipt["metric_sources"][label] = "client_wall_App.deploy_same_definition"
                save()
            async with asyncio.timeout(GPU_PHASE_LIMIT):
                model = modal.Cls.from_name(name, "BenchModel", environment_name=env_name)()
                start = perf_counter()
                info = await call(model.deployment_info)
                receipt["readiness_rpc_s"] = perf_counter() - start
                obs = info["environment_observation"]
                if (info["spec_hash"] != intent_digest(spec) or info["cache_fingerprint"] != fingerprint
                    or not info.get("container_id") or (prior and prior["container_id"] == info["container_id"])):
                    raise RuntimeError("Runtime, container or model identity mismatch")
                receipt.update(container_id=info["container_id"], environment_observation=obs,
                               engine_init_s=info["engine_initialization_seconds"],
                               runtime_setup_hook_s=info["startup_seconds"])
                if receipt["arm"] == "C":
                    receipt.update(compile_cache_state=obs["cache_before"], compile_cache_evidence=dict(
                        source="runtime_cache_manifest", verified=True,
                        reference=intent_digest(prior) if prior else obs["runtime_fingerprint"] + "/" + cache_id,
                        prior_container_id=prior["container_id"] if prior else None))
                prefix = result_prefix(spec, name, "001", "t2i")
                for i, item in enumerate(CASES):
                    start = perf_counter()
                    row = await call(model.generate_one, item, prefix, fingerprint, info["spec_hash"])
                    elapsed = perf_counter() - start
                    if row.get("status") != "completed" or row.get("benchmark_container") != info["container_id"]:
                        raise RuntimeError("Missing same-container completion receipt")
                    ref = {"path": prefix + "/" + row["file"], "sha256": row["sha256"], "size": row["bytes"]}
                    png = await asyncio.to_thread(read_image, ref, volume)
                    receipt["results"].append(dict(id=item["id"], artifact=ref, **inspect_image(png)))
                    (out / (item["id"] + ".png")).write_bytes(png)
                    if i:
                        metrics["warm_infer_s"].append(elapsed)
                    else:
                        metrics["first_infer_s"] = elapsed
                    receipt["metric_sources"]["warm_infer_s" if i else "first_infer_s"] = SCOPE
                    save()
                done = await call(model.deployment_info)
                if done["container_id"] != info["container_id"]:
                    raise RuntimeError("Benchmark container changed")
                receipt.update(environment_observation=done["environment_observation"], resources=done["resources"])
                if receipt["arm"] == "C":
                    sealed = await call(model.commit_compiler_cache)
                    if sealed["container_id"] != info["container_id"] or not obs.get("cache_id"):
                        raise RuntimeError("Compiler cache commit did not come from this container")
                    receipt["compiler_sample"] = sealed["sample"]
        receipt["status"] = "passed"
    except BaseException as exc:
        receipt.update(status="failed", error_type=type(exc).__name__)
        raise
    finally:
        try:
            if deploying:
                async with asyncio.timeout(STOP_LIMIT):
                    handle = app if app.app_id else await modal.App.lookup.aio(name, environment_name=env_name)
                    receipt["app_id"] = handle.app_id
                    await handle.stop.aio()
                    receipt["cleanup"] = "stop_acknowledged"
        except Exception:
            receipt.update(status="failed", cleanup="unconfirmed_check_unique_app")
            raise
        finally:
            save()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("025", "033"), help="FLUX.3 Klein vLLM workload (033 is its historical alias)")
    parser.add_argument("--arm", choices=tuple("ABCD"), required=True)
    parser.add_argument("--experiment", required=True)
    parser.add_argument("--region", default="us-east")
    parser.add_argument("--snapshot-base", choices=tuple("ABC"))
    parser.add_argument("--prime-from", type=Path, help="Prior successful C report; reuse on a fresh container")
    parser.add_argument("--execute", action="store_true", help="Paid single-arm run (A/B/C only)")
    parser.add_argument("--profile", help="Explicit existing Modal profile")
    parser.add_argument("--environment", help="Explicit existing Modal environment")
    parser.add_argument("--output", type=Path, help="A new evidence directory")
    args = parser.parse_args(argv)
    try:
        spec, receipt = plan(args.arm, args.experiment, args.region, args.snapshot_base)
        prior = read_json(args.prime_from) if args.prime_from else None
        if args.prime_from and not isinstance(prior, dict):
            raise ValueError("Primer must be a report object")
        if not args.execute:
            if prior is not None:
                check = dict(receipt)
                if prior.get("source_commit") and prior.get("target"):
                    check["workload_id"] = intent_digest([receipt["workload_id"], prior["target"], prior["source_commit"]])
                prime_info(prior, check)
            print(json.dumps(receipt, indent=2))
            return
        if not receipt["live_supported"]:
            parser.error("D is plan-only; a separate deployed snapshot capture/restore acceptance is required")
        if not args.output or not args.profile or not args.environment:
            parser.error("Execution requires --output, --profile and --environment")
        if (os.environ.get("MODAL_PROFILE") != args.profile or os.environ.get("MODAL_ENVIRONMENT") != args.environment
                or any(os.environ.get(k) for k in ("MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET", "MODAL_SERVER_URL"))):
            parser.error("Explicitly select matching MODAL_PROFILE and MODAL_ENVIRONMENT without credential/server overrides")
        from runtime.config.storage import runtime_volume_name
        target = [args.profile, args.environment, runtime_volume_name()]
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        status = subprocess.check_output(
            ["git", "status", "--porcelain", "--untracked-files=all", "--", "runtime", "tools",
             PILOT.parent.relative_to(ROOT).as_posix()], cwd=ROOT)
        if status.strip():
            raise ValueError("Run the benchmark from a clean committed checkout")
        receipt.update(target=target, source_commit=commit,
                       workload_id=intent_digest([receipt["workload_id"], target, commit]))
        asyncio.run(execute(spec, receipt, args.output, prior, args.region, args.environment))
    except (OSError, ValueError) as exc:
        parser.exit(2, str(exc) + "\n")


if __name__ == "__main__":
    main()
