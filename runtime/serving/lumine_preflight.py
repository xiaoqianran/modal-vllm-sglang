"""CPU-only SASH import check, remotely importable under /opt/runtime."""
import sys

def check_lumine_import():
    import subprocess
    import torch
    if torch.cuda.is_available():
        raise RuntimeError("CPU preflight must not expose a GPU")
    subprocess.run([sys.executable, "-m", "sash.check_install", "--imports-only"], check=True, timeout=90)
    return {"imports_only": True, "python": sys.version.split()[0], "torch": str(torch.__version__),
            "cuda_runtime": torch.version.cuda, "gpu_visible": False}
