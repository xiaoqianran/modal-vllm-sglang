"""ASGI middleware for compatible LLM servers."""


def configure_auth(argv):
    argv.extend(["--middleware", "runtime.serving.llm_auth.BearerAuth"])


def kernel_cache_env(spec, namespace):
    """Persist native compiler artifacts, separate from weight inventory."""
    if spec.get("persistent_kernel_cache") != "vllm" or not namespace:
        return {}
    from runtime.config.model_cache import cache_directory
    root = cache_directory(spec) + "/engine-cache/" + namespace
    return {
        "VLLM_CACHE_ROOT": root + "/vllm",
        "TRITON_CACHE_DIR": root + "/triton",
        "TORCHINDUCTOR_CACHE_DIR": root + "/inductor",
        "CUDA_CACHE_PATH": root + "/cuda",
        "FLASHINFER_WORKSPACE_BASE": root + "/flashinfer",
    }
