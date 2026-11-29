# Official CUDA wheel upgrade (2026-11-29)

SGLang production stays on the existing hashed cu130 lock until a complete compatible
wheel set is available. MOSS and MiniMax vLLM defaults now use the resolved cu132 lock. Locally compiled extensions are allowed only from pinned upstream source with a recorded build recipe. Do not retag existing binaries, bypass dependency resolution or edit released wheel metadata.

SGLang: the current pinned 20261124 framework and published sglang-kernel 0.4.11
require torch==2.14.1. Official torch 2.15.0+cu134 exists, but the official
https://docs.sglang.io/whl/cu134/ index currently exposes only sgl-deep-ep-v25.
That is a different distribution from the pinned sgl-deep-ep. The SGLang
Dockerfile.cu134 uses matching locally built extensions by default. Do not
replace the existing kernel, deep-gemm, deep-ep, FA3 or flash-MLA by changing
only the suffix. Build missing wheels from the pinned upstream source using the cache workflow below; use a new lock.

vLLM: official 0.34.0 pins torch==2.14.0. The cu134 and fixed 0.34.0 cu132 index
probes returned 404. The official cu132 nightly index exposes commit
77b42a28490136bfc7743b2f2a09764b60b2e26d. Its source still pins torch==2.14.0,
torchvision==0.29.2, torchaudio==2.11.1 and flashinfer-python==0.7.4.
The candidate input intentionally preserves upstream dependencies; resolving
may fail, and even a successful resolve is not proof of Omni compatibility.

Resolve the candidate independently of all production model.json files:

    uv pip compile --no-config --python-version 3.12 --python-platform x86_64-manylinux_2_39 --torch-backend cu132 --index-url https://pypi.org/simple --only-binary vllm,vllm-omni,torch,flashinfer-python,triton --generate-hashes --no-header --no-annotate experiments/cuda-wheel-upgrade/vllm-cu132.in -o runtime/serving/locks/vllm-omni-0.34.0-nightly-cu132.txt

Only after a successful resolution, review all ABI-sensitive pins, official
wheel hashes, FlashInfer CUDA cache availability and driver support; create
separate candidate model profiles and run image build, real inference and
snapshot tests before replacing production defaults. Existing model cache,
GPU configuration and cu130 profiles must remain intact.

References:
- https://download.pytorch.org/whl/cu134/torch/
- https://docs.sglang.io/whl/cu134/
- https://github.com/sgl-project/sglang/blob/main/docker/Dockerfile.cu134
- https://wheels.vllm.ai/nightly/cu132/vllm/
- https://github.com/vllm-project/vllm/releases/tag/v0.34.0

Resolution succeeded: 261 packages, 49.25 seconds. MOSS and MiniMax vLLM model.json now use cu132; cu130 profiles are retained for rollback. Image build and actual GPU inference require remote verification.


## Build and cache missing SGLang cu134 wheels

From the project root with the existing Modal credentials and Docker Buildx
(Linux amd64 builder, Docker Desktop in Linux mode on Windows):

    uv run python -m tools.build_sglang_wheels --jobs 4

The script checks the committed cache before invoking Docker, uses the official
SGLang cu134 wheel builder stages (not the inference container), pins SGLang,
DeepGEMM, DeepEP source commits and the x86_64 PyTorch builder image digest,
and aligns the kernel source's Torch pins to the actual cu134 build. It
exports exactly three wheels, checks native payloads and package metadata,
streams SHA-256, uploads to the existing model-store V2, verifies sizes and
publishes manifest.json last. Failed builds cannot replace a committed
generation. Parallel builders cannot overwrite the first committed marker;
unreferenced generations can be removed manually. Change the recipe schema
when changing build semantics; package/build-tool dependencies inside the
upstream recipe are not all pinned, so byte-for-byte reproducibility is not claimed.

To retrieve an already published, verified set:

    uv run python -m tools.build_sglang_wheels --fetch .runtime/sglang-cu134-wheels

Use that directory as --find-links for the subsequent Linux dependency lock
resolution. Wheel hashes must be checked when installing the new image.
This cache is not a deployment-ready engine: the pinned SGLang framework still
requires torch==2.14.1, upstream cu134 removes the incompatible optional FA3
dependency, and the DeepEP runtime requires NCCL 2.31.2 and GDRCopy support.
The framework and complete dependency graph must be aligned and verified
before either production model.json is switched to cu134. No existing model
weights or cu130 locks are modified.
