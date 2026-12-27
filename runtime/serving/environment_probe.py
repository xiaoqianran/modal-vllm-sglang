"""Opt-in benchmark diagnostics. Not imported by production services."""
from importlib import metadata
from pathlib import PurePosixPath
import platform
from pathlib import Path
import re
import sys

from runtime.tasks.task_identity import intent_digest
from runtime.utils.files import sha256_file


def validate_benchmark(spec):
    b = spec["environment_benchmark"]
    if (not isinstance(b, dict) or set(b) != {"cache_id", "recipe_id", "region", "persistent", "expected_identity", "sample"}
            or spec.get("service") != "flux-3-klein-omni" or spec.get("memory_snapshot") != "off"
            or not re.fullmatch(r"envbench-[0-9a-f]{32}", str(spec.get("app_name")))
            or not re.fullmatch(r"[0-9a-f]{32}", str(b.get("cache_id")))
            or not re.fullmatch(r"[0-9a-f]{64}", str(b.get("recipe_id")))
            or not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)+", str(b.get("region")))
            or type(b.get("persistent")) is not bool
            or spec.get("gpu") != "L40S" or spec.get("max_containers") != 1
            or any(spec.get(k) != v for k, v in (("min_containers", 0), ("max_inputs", 1),
                                                  ("buffer_containers", 0), ("target_inputs", 1)))):
        raise ValueError("Invalid isolated environment benchmark")
    if b["expected_identity"] is not None:
        if not b["persistent"] or not re.fullmatch("[0-9a-f]{64}", str(b["expected_identity"])):
            raise ValueError("Invalid primer fingerprint")
        evidence = b["sample"]
        if (not isinstance(evidence, dict) or set(evidence) != {"path", "sha256"}
            or not isinstance(evidence["path"], str) or not evidence["path"]
            or PurePosixPath(evidence["path"]).is_absolute() or ".." in evidence["path"].split("/")
            or "\\" in evidence["path"] or not re.fullmatch("[0-9a-f]{64}", str(evidence["sha256"]))):
            raise ValueError("Invalid compiler artifact identity")
    elif b.get("sample") is not None:
        raise ValueError("Unexpected compiler artifact without a primer")


def configure(spec, machine):
    """Isolate executable caches by experiment, recipe, software and hardware."""
    bench = spec["environment_benchmark"]
    run = bench["cache_id"]
    validate_benchmark(spec)
    packages = {name: metadata.version(name) for name in
                ("vllm", "vllm-omni", "torch", "triton", "diffusers", "flashinfer-python")}
    hardware = {k: machine.get(k) for k in ("gpu_name", "driver_version", "cpu_model", "cpu_flags_hash")}
    if not all(hardware.values()) or "L40S" not in hardware["gpu_name"]:
        raise RuntimeError("Cannot verify the requested L40S benchmark hardware and driver")
    if not all(packages[k].split("+")[0] == "0.34.0" for k in ("vllm", "vllm-omni")):
        raise RuntimeError("Benchmark requires the pinned vLLM/vLLM-Omni pair")
    inventory = sorted((str(d.metadata.get("Name") or "").lower(), d.version) for d in metadata.distributions())
    inventory_sha = intent_digest(inventory)
    fingerprint = intent_digest({"recipe": bench["recipe_id"], "inventory": inventory_sha, "libc": platform.libc_ver(),
                                 "python": sys.version, "hardware": hardware})
    if bench.get("expected_identity") and bench["expected_identity"] != fingerprint:
        raise RuntimeError("Primed cache runtime/driver fingerprint changed")
    base = Path("/data/benchmarks/compiler" if bench["persistent"] else "/tmp/env-bench") / run / fingerprint
    populated = has_files(base)
    if populated != bool(bench.get("expected_identity")):
        raise RuntimeError("Expected a new empty cache or the previously verified primed cache")
    if bench.get("sample"):
        sample = base / bench["sample"]["path"]
        if not sample.resolve().is_relative_to(base.resolve()) or sha256_file(sample) != bench["sample"]["sha256"]:
            raise RuntimeError("Committed compiler artifact changed or disappeared")
    base.mkdir(parents=True, exist_ok=True)
    evidence = dict(runtime_fingerprint=fingerprint, packages=packages, package_inventory_sha256=inventory_sha, python=sys.version,
                    **hardware, region=machine.get("region"), cloud=machine.get("cloud"),
                    cache_before="primed" if populated else "empty", cache_id=run)
    env = {k: str(base / v) for k, v in {
        "VLLM_CACHE_ROOT": "vllm", "TORCHINDUCTOR_CACHE_DIR": "inductor",
        "TRITON_CACHE_DIR": "triton", "CUDA_CACHE_PATH": "cuda",
    }.items()}
    return env, evidence, base


def compiler_sample(root):
    files = (p for p in root.rglob("*") if p.is_file() and not p.is_symlink()
             and p.suffix.lower() in {".so", ".cubin", ".ptx", ".ttir", ".ttgir", ".py"}
             and p.stat().st_size and p.resolve().is_relative_to(root.resolve()))
    sample = next(files, None)
    if sample is None:
        raise RuntimeError("No identifiable compiled artifact in benchmark cache")
    return {"path": sample.relative_to(root).as_posix(), "sha256": sha256_file(sample)}


def has_files(root):
    return root.is_dir() and any(p.is_file() and p.stat().st_size for p in root.rglob("*"))
