# MAGI-2 482B / SGLang Diffusion / B200+:4

Private, non-commercial research candidate, not part of the deployable model
catalog or public HTTP gateway. MAGI-2 uses the original
[MAGI Model Community License](https://huggingface.co/sand-ai/MAGI-2/blob/main/LICENSE);
commercial or hosted inference for others requires written authorization.
No upgrade to the existing media services or defaults.

## Plan (free; no remote allocation)

```powershell
uv run python models/video-005-magi2-sglang/download_model.py
uv run python models/video-005-magi2-sglang/acceptance.py --phase gpu
```

Pinned engine: upstream SGLang nightly 2026-12-31 (`13017fa037`), CPython
3.12 and CUDA 13.4 / Torch 2.15.0+cu134 / FlashInfer 0.7.8. The 238-package
Linux dependency lock is independently resolved with wheel-only hashes.
Official FlashInfer cu134 SM100a and SM103a cache artifacts are hash-pinned in
the build recipe, alongside its metadata and cubin wheel. First-use
CuTe/Triton compilation may still be necessary; no GPU build or cold
startup timings claimed.

The [SGLang cookbook](https://docs.sglang.io/cookbook/diffusion/SandAI/MAGI-2)
calls for EP4, TP1, Ulysses4 and resident 40-layer DiT on B200/B300, with
`nvfp4_cost` preserving BF16 audio/text activations and the first two steps.
The candidate refuses a mixed or non-Blackwell four-device allocation.
`B200+:4` allows the provider to allocate either type at B200 rates.
Default baseline is 2s 720p/25fps, seed 42, 16 steps, no step cache. Use
`--seconds 5` after smoke acceptance and `--cache-s5` only after a same-input
quality comparison (video steps skipped; audio remains all 16).
The B300 reference benchmark does not establish B200 performance.

## Explicitly authorized execution only

1. CPU download: same existing `model-store` Volume **V2**, `/inference`
   namespace, shared-HF cache, `modal-benchmark` coordinator and verified
   publication. The pinned prequantized NVFP4 model contains 41 shards;
   text encoder 11 shards, TurboVAED, Wan VAE and EAR VAE are separate
   pinned inputs. No examples or unrelated component weights are fetched.
   Model weight license and access must be checked before fetching.
2. CPU environment acceptance builds the wheel recipe, validates all
   components and assembles the official Base directory layout using
   symlinks, then checks the native CLI's expected flags.
3. Only after a passed CPU receipt, trigger a bounded GPU acceptance.
   The timeout is 720s plus startup timeout 480s, one container, no retries,
   and short scale-down. Provision 384 GiB host RAM as a conservative
   initial request, not a measured peak. Obtain explicit approval for the
   worst-case budget before running. Use a unique run ID and output path.

```powershell
uv run python models/video-005-magi2-sglang/download_model.py --execute
uv run python models/video-005-magi2-sglang/acceptance.py --phase environment --profile huaianer --workspace huaianer --run-id cpu-check --output outputs/magi2/cpu.json --execute
# Only after GPU authorization:
uv run python models/video-005-magi2-sglang/acceptance.py --phase gpu --profile huaianer --workspace huaianer --run-id smoke-001 --output outputs/magi2/smoke-001/receipt.json --preflight outputs/magi2/cpu.json --execute
```

After CPU acceptance, the private full-quality three-clip run uses a single
local SGLang generator and its original worker processes for three sequential
requests. The fixed prompts describe original scenes with environmental
audio only; 5s / 720p / 25 fps / 16 steps, mixed NVFP4 and no step skipping.

```powershell
uv run python models/video-005-magi2-sglang/acceptance.py --phase gpu --seconds 5 --batch-three --profile huaianer --workspace huaianer --run-id three-001 --output outputs/magi2/three-001/receipt.json --preflight outputs/magi2/cpu.json --execute
```

The batch saves each clip and SHA receipt before starting the next, with
per-clip elapsed times and worker PIDs for model-reuse verification. The
original 2-second smoke mode remains unchanged.

The run prints App and FunctionCall IDs, records actual GPU names/capability
and sampled VRAM, wall time and validated audiovisual output SHA-256 in
`/data/model-results/magi2-sglang/<run-id>`, and transfers verified MP4 to the
local receipt directory. Inspect failures and independently verify app stops
and GPU containers disappear before retrying.

Status: CPU-side config, dependency lock, pinned upstream metadata and local
tests only. **No cloud model download, image build, GPU inference, latency,
or audio quality validation has been performed for this candidate.**
