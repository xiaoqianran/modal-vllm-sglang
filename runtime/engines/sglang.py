"""Pika SGLang compilation cache and readiness policy."""
from runtime.config.model_cache import cache_directory
from runtime.tasks.task_identity import intent_digest


def health_options(spec):
    return {"interval": 0.5} if spec["service"] == "pika" else {}


def kernel_cache_namespace(identity):
    """Reuse executable caches only within one verified deployment/hardware."""
    keys = ("deployment_version", "spec_hash", "gpu_name", "driver_version",
            "cpu_model", "cpu_flags_hash")
    if any(not identity.get(key) for key in keys) or identity["deployment_version"] == "manual":
        return None
    return intent_digest({key: identity[key] for key in keys})


def pika_kernel_cache_env(spec, identity):
    if spec.get("service") != "pika":
        return {}
    namespace = kernel_cache_namespace(identity)
    if not namespace:
        return {}
    root = cache_directory(spec) + "/sglang/kernel-cache/" + namespace
    # Explicit JIT root is needed on the pinned SGLang nightly (#35621).
    # Diffusion may otherwise select its model/overlay root for Triton/Inductor.
    return {
        "SGLANG_CACHE_DIR": root + "/sglang",
        "SGLANG_JIT_CACHE_DIR": root + "/sglang/jit",
        "TRITON_CACHE_DIR": root + "/triton",
        "TORCHINDUCTOR_CACHE_DIR": root + "/inductor",
        "CUDA_CACHE_PATH": root + "/sglang/nv",
        "FLASHINFER_WORKSPACE_BASE": root + "/sglang",
    }
