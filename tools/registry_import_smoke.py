"""Source-imported CPU-only registry readiness probe."""
import importlib
import importlib.metadata
from time import perf_counter


def smoke():
    start = perf_counter()
    versions = {}
    for module, dist in (("torch", "torch"), ("vllm", "vllm"), ("vllm_omni", "vllm-omni")):
        importlib.import_module(module)
        versions[dist] = importlib.metadata.version(dist)
    return {"packages": versions, "python_import_seconds": perf_counter() - start,
            "gpu_used": False, "model_loaded": False}
