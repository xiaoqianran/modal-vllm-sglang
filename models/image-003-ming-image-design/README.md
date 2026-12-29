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



## Opt-in cold-start research profile (not default)

Use `python tools/ming_design_coldstart.py` to inspect the offline plan. Its
`--build --receipt <path>` is CPU-only; `--execute --receipt <path> --baseline
<verified-prior-PNG> --output <new-directory>` runs one isolated PRO6000
container, bounded to <20 minutes. The command requires explicit
`MODAL_PROFILE=zhangchenzer` and `MODAL_ENVIRONMENT=main`. It will not deploy
or modify existing production services. The baseline hash is tied to the
previous 2K/seed42 acceptance; warm and cold calls share it.

The candidate changes stage0's text-only multimodal profiling and the KV cache
capacity to 12 GiB, retaining max_model_len=4096. The original service's
measured KV cache was 15.05 GiB; the explicit lower cap protects headroom when
skipping dummy multimodal encoder activations. Stage1 disables FlashInfer
autotuning, not the BF16 model or the original regional compilation. Both
weights, seed, resolution, 12 denoising steps, CFG and sampler defaults remain
unchanged. Autotune changes kernel selection, so numeric/pixel equivalence is
verified, not assumed. The tool reports per-channel pixel MAD and RMS, SHA256,
local SSIM when available (otherwise explicitly labeled global SSIM), SDK
times, peak GPU memory and independent teardown evidence. Do not use this
text-only startup candidate for image-conditioned tasks.

Source authority for flags: [vLLM v0.34.0 multimodal config](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/config/multimodal.py),
[vLLM worker manual KV allocation](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/worker/gpu_worker.py),
[vLLM-Omni v0.34.0 stage config](https://github.com/vllm-project/vllm-omni/blob/v0.34.0/vllm_omni/config/stage_config.py),
and [Omni diffusion FlashInfer autotuning](https://github.com/vllm-project/vllm-omni/blob/v0.34.0/vllm_omni/diffusion/worker/diffusion_worker.py).

### Real PRO6000 comparison (2026-12-29)

Same checkpoint, BF16 2048×2048, 12 steps, CFG=1, seed42, identical text
prompt, one container per arm; baseline and candidate were separate
PRO6000 allocations (not hardware-counter controlled repeated trials).

| Metric | Baseline | Opt-in candidate |
|---|---:|---:|
| Native engine initialization | 214.413 s | 209.315 s |
| SDK startup | 219.050 s | 217.719 s |
| Native first image | 16.15 s | 16.69 s |
| Native warm image | 11.44 s | 11.48 s |
| SDK first image, incl. publication | 21.579 s | 26.359 s |
| SDK warm image, incl. publication | 15.046 s | 17.641 s |
| Peak sampled device VRAM | 89,354 MiB | 87,210 MiB |

Both candidate PNGs were SHA-256 and pixel identical to the previous sample:
`b8a29db3b41fe5a2ef4ce8463eddba9801e1f27d7ccd282a0efcb7205ee5ffab`.
RGBA channel MAD/RMS=0, global RGB SSIM=1.0; this proves only the tested
prompt/seed, not unrestricted numerical equivalence. The candidate's
12-GiB KV budget reported 309,720 cache tokens and retained 4096 max context.
The seven synthetic multimodal inputs no longer appeared in the stage0
profiling log. Stage1's mandatory 512² two-step dummy run was still
approximately 24 seconds despite disabling autotune; there was no
material warm-speed gain. Publication latency varied, so SDK timing
is not a pure engine metric.

The unchanged wheel layers were reused: candidate CPU dependency image
build 69.924 s (baseline cold build 276.712 s; not a same-cache benchmark),
typed upstream YAML verification passed, private image was not rebuilt at
publication. Single GPU app `ap-fEMFcZvZIjneINAp0Lnqs8` was verified
terminal stopped, owned containers empty. No production switch is
recommended. Further cold-start work should evaluate supported weight
prefetch on Modal's 9P-backed Volume with sufficient host RAM, or GPU
Snapshot where independently supported. Avoid patching out the official
startup dummy run merely to move startup cost into the first user request.

