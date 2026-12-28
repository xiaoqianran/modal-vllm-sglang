"""CPU-only import and version probe; never initialize a CUDA device."""
def check_wheels():
    import importlib
    import importlib.metadata as metadata
    import sys
    import torch
    assert not torch.cuda.is_available(), "Unexpected GPU in CPU preflight"
    assert torch.__version__.split("+")[0] == "2.12.0"
    assert torch.version.cuda == "13.0"
    result = {"python": sys.version.split()[0], "torch": str(torch.__version__), "cuda_runtime": torch.version.cuda,
              "gpu_visible": False, "extensions": {}}
    for dist, module in [("flash-attn", "flash_attn_2_cuda"), ("causal-conv1d", "causal_conv1d_cuda")]:
        record = {"version": metadata.version(dist)}
        try:
            importlib.import_module(module)
            record["native_import"] = True
        except Exception as exc:
            record.update(native_import=False, error=f"{type(exc).__name__}: {exc}")
        result["extensions"][dist] = record
    return result
