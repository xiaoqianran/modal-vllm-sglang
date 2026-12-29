# Ming-Image-0.2-Design

Single RTX PRO 6000 (96 GB, SM120) target; vLLM-Omni/vLLM 0.34.0, Python 3.12, PyTorch 2.14.0+cu130, BF16 and Triton. Prior B300 2K generation passed on the earlier recipe; the updated single-PRO6000 wheel/cache recipe passed real GPU acceptance on 2026-12-29. GPU Snapshot is off until restoration is independently validated.

Stage 0 uses Triton MoE/attention and native sampling to avoid FlashInfer CUTLASS cold-start JIT. The Ming-specific dependency lock pins NVCC, CRT, NVVM and CCCL to CUDA 13.0-compatible versions. The image build compiles a small CUDA probe including FlashInfer CCCL headers for SM120a only.


## Build and incremental compilation

Self-built Modal Debian Slim + uv, not a third-party OCI image. The hash-locked
engine requirements use official FlashInfer 0.7.3 cubin, CUDA 13.0 shim and
SM120f AOT provider wheels (release asset SHA-256 pinned). The discovery shim is installed separately with hashed, wheel-only, no-deps installation: its metapackage otherwise requires unrelated GPU architectures. Keep the existing
CUDA toolkit pins and compile only a small SM120a header/ABI probe; do not
recompile vLLM or the FlashInfer provider from source. Other unseen runtime
kernels/shapes can still require JIT. Modal caches unchanged image layers.

The existing versioned dependency image tool can prepare a reusable immutable
image with `tools/prepare_image.py` (plan first; build explicitly). Runtime
vLLM/Inductor/Triton/CUDA/FlashInfer caches are isolated on model-store V2 by
deployment version (including the lock), spec identity, actual GPU/driver and
CPU flags. Startup and orderly shutdown commit the cache; SDK artifact
publication also commits the Volume. Missing identity means local ephemeral
cache rather than unsafe reuse. New resolution/shape or changed environment
may need fresh compilation. Measure first and repeated requests in distinct
containers before claiming a speedup.

## Studio / tasks

Use the existing Atelier model selector or workflow `ming-design-t2i`.
The model's `resolution_profiles` is the shared source of truth for both Studio and the task planner.

| Preset | Aspect ratio | Native size |
| --- | --- | --- |
| 1k | 1:1 | 1024 x 1024 |
| 2k | 1:1 | 2048 x 2048 |
| 2k | 16:9 | 2560 x 1440 |
| 2k | 4:3 | 2432 x 1824 |
| 2k | 2:3 | 1664 x 2496 |

Default: 2048 x 2048, 12 steps, CFG 1.0. The task seed is optional and
deterministic when omitted. The existing project/Hugging Face delivery pipeline
handles formal artwork; GPU smoke-test files are not gallery entries.

See [acceptance and regression record](../../docs/ming-image-acceptance.md) for measured timing, resource peaks and the build/startup regressions.

For ordered editable RGBA layers, see the separate [Ming Design-Layer SGLang candidate](../image-003-ming-image-design-layer-sglang/README.md). Both belong to image family 003; the default remains Design text-to-image.
