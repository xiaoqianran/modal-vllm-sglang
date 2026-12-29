"""Expose the verified local 0.2 snapshot under its exact model name to SGLang."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile

REVISION = "3538f4c311cf8f5256d631ddb7f47793f741aa2e"
NAME = "Ming-Image-0.2-Design"

def model_view(source, root):
    source = Path(source).resolve()
    if not source.is_dir() or REVISION not in source.parts or NAME not in source.parts:
        raise ValueError("Expected verified Ming Design 0.2 pinned snapshot")
    target = Path(root) / NAME
    target.symlink_to(source, target_is_directory=True)
    return target

def main():
    source, port = sys.argv[1:]
    gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.total",
                                    "--format=csv,noheader,nounits"], text=True, timeout=10).strip().splitlines()
    if len(gpu) != 1 or "RTX PRO 6000" not in gpu[0] or int(gpu[0].rsplit(",", 1)[1]) < 90 * 1024:
        raise RuntimeError("Expected one 96GB RTX PRO 6000")
    print("ming_design_sglang_gpu:", gpu[0], flush=True)
    path = model_view(source, tempfile.mkdtemp(prefix="ming-design-0.2-"))
    os.execv(sys.executable, [sys.executable, "-m", "sglang.multimodal_gen.runtime.entrypoints.cli.main",
        "serve", "--model-path", str(path), "--host", "0.0.0.0", "--port", port,
        "--backend", "sglang", "--performance-mode", "speed", "--warmup-mode", "off",
        "--vae-tiling", "false"])

if __name__ == "__main__":
    main()
