"""Keep the existing WanGP recipe untouched; UltraShape's cubvh builds only in a CPU image layer."""
import importlib
from pathlib import Path
import shlex
import sys

from .common import CUBVH, ROOT, ULTRA
from runtime.serving.mesh_gpu import PRO,cache_env,tool_install_commands,gpu_profile


def image_for(model,gpu=PRO):
    from runtime.serving.modal_setup import runtime_image
    sys.path.insert(0, str(ROOT.parents[1] / "models" / "3d-001-wangp-pixal3d"))
    base_recipe = importlib.import_module("wangp_preflight")
    apt = ["git", "ffmpeg", "libgl1", "libglib2.0-0", "libportaudio2", "libsndfile1", "build-essential", "pkg-config"]
    if model == "hi3d":
        commands = base_recipe.image_commands() + ["uv pip install --system --only-binary=:all: trimesh==4.4.7 --no-deps"]
        base = "debian_slim"
    else:
        # Official cu121 wheels cannot execute native SM120 kernels. Build only the missing
        # C++/CUDA sparse extractor for torch 2.10/cu130, SM120; never pip-install on the GPU.
        base = "nvidia/cuda:13.0.2-devel-ubuntu24.04"
        commands = [
            "git init /opt/UltraShape && cd /opt/UltraShape && git fetch --depth=1 https://github.com/PKU-YuanGroup/UltraShape-1.0.git " +
            ULTRA + " && git checkout --detach FETCH_HEAD && test $(git rev-parse HEAD) = " + ULTRA,
            "uv pip install --system --only-binary=:all: --index-url https://download.pytorch.org/whl/cu130 torch==2.10.0 torchvision==0.25.0",
            "uv pip install --system --no-deps antlr4-python3-runtime==4.9.3", # pure Python, upstream publishes only an sdist
            "printf '%s\\n' 'torch==2.10.0' 'torchvision==0.25.0' >/tmp/refine-constraints.txt && "
            "uv pip install --system -c /tmp/refine-constraints.txt --only-binary=:all: setuptools==75.8.0 wheel==0.45.1 ninja==1.11.1.4 "
            "trimesh==4.4.7 pillow==11.3.0 numpy==1.26.4 scipy==1.13.1 huggingface-hub==0.25.2 "
            "diffusers==0.30.0 transformers==4.37.2 accelerate==1.1.1 omegaconf==2.3.0 "
            "scikit-image==0.24.0 einops==0.8.1 timm==1.0.22 opencv-python-headless==4.10.0.84 "
            "pytorch-lightning==1.9.5 torchmetrics==1.4.3 pybind11==2.13.6 kiui==0.4.1",
            "uv pip install --system --no-deps --require-hashes " + shlex.quote(base_recipe.WHEELS[0]),
            "git init /opt/cubvh && cd /opt/cubvh && git fetch --depth=1 https://github.com/ashawkey/cubvh.git " +
            CUBVH + " && git checkout --detach FETCH_HEAD && git submodule update --init --recursive && "
            "CC=/usr/bin/gcc CXX=/usr/bin/g++ CUDAHOSTCXX=/usr/bin/g++ CUDA_HOME=/usr/local/cuda TORCH_CUDA_ARCH_LIST="+gpu_profile(gpu)["architecture"]+" MAX_JOBS=4 python -m pip wheel --no-build-isolation --no-deps -w /opt/refiner-wheels . && "
            "uv pip install --system --no-deps /opt/refiner-wheels/cubvh-*.whl && uv pip check --system",
            "uv pip install --system --only-binary=:all: --no-deps pymeshlab==2022.2.post3 && uv pip check --system",
        ]
    return runtime_image(base, python_version="3.11", uv_packages=["uv"], apt_packages=apt,
                         env={"PYTHONUNBUFFERED": "1",**cache_env(gpu,model,root="/data/inference/compile-cache")}, commands=commands+tool_install_commands(gpu))
