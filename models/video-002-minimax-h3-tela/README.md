# MiniMax H3 — Tela v0.5.26

CPU preparation pins checkpoint, VAEs and the official MiniMax-H3 **50-layer pre-norm**
text encoder before GPU startup. It prefers the exact pinned Comfy-Org encoder file
(verified header, size and CPU payload SHA-256), or reuses an existing verified 50-layer
derived cache whose complete canonical SHA-256 matches the official file. The derived
view references immutable original shards locally and checks all physical tensors.
If neither is available, CPU preparation downloads the pinned official encoder.

A complete 64-layer Qwen3-VL/Pika encoder is not interchangeable: H3 consumes the
unnormalized hidden state after layer 50, while Tela's normal encoder executes every
visible layer. Never silently select that full 64-layer checkpoint. The explicit
Plato donor path remains separate. The 50-layer semantic correction was validated
with a single FL2VA/Pika sample in Tela v0.6.1; this production change retains the
v0.5.26 release and has not re-run the other model paths on GPU.


The existing `modal run models/video-002-minimax-h3-tela/app.py --kind video|image --prompt ...` path remains a warm HTTP server with its previous settings (except the pinned Tela release update). Optional capabilities below use one-shot native `tela render` on RTX PRO 6000 Blackwell; they share the same model-store Volume and explicit CPU preparation. They are CLI/SDK capabilities, not added Studio/API routes.

## Protected HTTP deployment (offline contract tested)

The original SDK entry points remain available. Deploying this app also registers
a Modal Proxy Auth protected native HTTP gateway for basic H3 image/video tasks.
Use the deployed endpoint URL with `?kind=image` for
`/v1/images/generations` or `?kind=video` for `/v1/videos` and the corresponding
video job status/content routes. Include the kind parameter on subsequent
requests to select the same model pool. Use authorized Modal Proxy credentials;
no embedded key or public unauthenticated route is added.

This HTTP adapter has not been deployed or GPU-validated in this integration.
It does not expose advanced rendering or enable the experimental snapshot
worker, and does not change model checkpoints or encoder selection.

## Examples

Run from the repository root in an authenticated Modal profile with the existing version-2 `model-store` Volume. Each advanced invocation allocates its own bounded GPU worker once; nothing is deployed persistently.

```powershell
$h3 = "models/video-002-minimax-h3-tela/app.py"

# Plain H3 video, unchanged warm-server default
modal run $h3 --kind video --prompt "A paper boat drifts across a quiet pond."

# Continuation: keep 39 source frames, generate to 124 frames total
modal run $h3 --operation extend --source input.mp4 --extend-frames 39 --frames 124 --prompt "The boat drifts toward a patch of sunlight."

# Dub: retain original encoded video and generate new audio
modal run $h3 --operation dub --source input.mp4 --prompt "Soft water ripples and distant birds."

# Storyboard: warm native renderer concatenates shots
modal run $h3 --operation shots --shots storyboard.json

# Masked still editing (white pixels edit, black preserve)
modal run $h3 --kind image --operation inpaint --source image.png --mask mask.png --denoise 0.65 --prompt "Replace the flower with a paper sculpture."

# Video FaceFix: mask region crop/detail/feather; source audio presence preserved
modal run $h3 --operation facefix --source input.mp4 --mask face-mask.mp4 --prompt "Natural skin and sharp eyes."

# Decoder-free pi-H3 1.5 (2 or 4 steps, no Video VAE)
modal run $h3 --operation pi-h3 --steps 4 --frames 73 --prompt "Clouds drift above mountains."

# AnyFlow 2.0 Ref2VA: 4-step video experiment, no input media
modal run $h3 --operation anyflow2 --frames 73 --prompt "Clouds drift above mountains."

# Native Ostris 2D VAE still
modal run $h3 --kind image --image-vae ostris --size 3552x4736 --prompt "A botanical illustration."

# Small encoder, explicit Plato projection (2b, 4b or 8b)
modal run $h3 --plato 2b --kind image --prompt "A wooden toy on a desk."

# Independent acceleration experiments; the defaults do not change.
modal run $h3 --step-cache liteca --steps 25 --prompt "Snow falls on a garden."
modal run $h3 --step-cache tea --steps 25 --prompt "Snow falls on a garden."
modal run $h3 --kind image --spectral speed --steps 28 --prompt "A sunlit stone courtyard."
modal run $h3 --dit nvfp4 --attention fp4 --spark --prompt "A balloon above a forest."
```

Example `storyboard.json`:

```json
[
  {"prompt": "Wide view of a quiet railway platform.", "frames": 39},
  {"prompt": "The same platform, wind moves the autumn leaves.", "frames": 73, "chain": true}
]
```

- Storyboards accept prompt, prompt_neg, frames **or** seconds, seed, cfg, chain/continue. Native shot continuity is used; arbitrary remote file paths/refmods in storyboard JSON are not accepted.
- Up to 64 shots with a 1024-frame budget, single generation up to 362 valid H3 frames (`5+17k`), input video up to 45 seconds, total input/output up to 512 MiB each. Explicit dimensions must be positive multiples of 32 (stills <=17 MP, video <=4.2 MP); continuation inherits source geometry, and dub requires inherited geometry. Explicit size may be used for masked edit detail.
- Advanced media transfers use unique version-2 Volume paths under `inference/minimax-h3-tela-advanced/<run_id>`. Inputs are SHA-256 verified in the worker; outputs have format/size checks, FFprobe stream validation, and a SHA-256 receipt. Local collection is streamed and atomic. Inputs and receipts remain in the existing Volume for recovery; no giant RPC media payload. For dub, the app requires audio output and matching FFmpeg stream-copy video packet SHA-256 (rejects any unexpected bitstream change).
- The preparation step pins new asset downloads to HF revisions. Existing named standard weights in the shared model store/cache are reused as in the legacy path; Plato projection files are independently SHA-256 checked and donor encoder shard completeness is checked. The donor is not the original 32B encoder: quality can change. Optional assets are downloaded only when requested.
- AnyFlow2 is an opt-in text-to-video experiment, using Ref2VA INT8, the original BF16 text encoder, the fixed Euler 4-step / CFG 1 / shift 12/3 schedule, and the [official adapter](https://huggingface.co/sfumato-ai/AnyFlow2-H3-safetensors/tree/307aed09492004934638de633180ac1b718b82fb). The 2,781,163,424-byte adapter is downloaded on CPU into a separate revision-scoped directory and SHA-256 verified before use. No Pika knots, supplied media, Plato donor, or step-cache combinations are enabled. No GPU acceptance or performance claim yet.
- LiteCa is exposed only for unmasked deterministic Euler generation with >=10 steps; it is mutually exclusive with Spectral Tracing. Other step-cache combinations that can silently disable upstream are not exposed through edit/continuation/DWD tasks. Video edits/continuation/storyboards use verified distilled INT8 checkpoint/LoRA schedules. NVFP4/NVFP4A8 opts into the actual NVFP4 weights and is Blackwell-only in this adapter. Attention precision selects Tela's supported `--quant attn=fp8|int8|fp4` kernels (SageAttention-style implementation in Tela, not a separate Python SageAttention package or unsupported `--sageattention` flag).

## Verification boundary

Pin: Tela source [v0.5.26 (653beed)](https://github.com/sfumato-ai/tela/tree/653beed99c32d467e848fbab55383c0b1ef86e99); [official CLI docs](https://github.com/sfumato-ai/tela/blob/653beed99c32d467e848fbab55383c0b1ef86e99/docs/cli.md). [Release archive](https://github.com/sfumato-ai/tela/releases/tag/v0.5.26) verified against GitHub API asset digest `72379e49013b21d967f68a9345c20fce5f6837e4ef264fb8cfe7caaa52f07195`.

CPU tests validate CLI construction, actual asset selections, incompatible options, input SHA, and atomic output collection. This change does **not** establish that the media tasks render successfully or faster on Modal GPUs; GPU runtime/cold-start speed and quality still need targeted measurements. No deployment or GPU allocation is required by the tests.

## Singularity V3 full INT8 / BF16 comparison

For controlled comparison; use a licensed deployment location. This does not change the default image/video service. The immutable V3 DiT ([model card](https://huggingface.co/DataifyResearch/Minimax-h3_Singularity_V3)) is pinned at revision `6a071b1cab44c5ace5b611644673683005d42653`, full INT8 34,004,507,622 bytes, SHA-256 `ad57a3e799d568194193c5035a0f947140b2630f0ed9125465d0b95338527c48`. CPU prep uses the shared-HF cache under `model-store/inference/shared-hf/<repo>/<revision>/model/`; both byte count and SHA-256 plus native loader ConvRot metadata for all 250 INT8 matrices are checked before GPU allocation. An explicit `--dit bf16` selects the full BF16 artifact at the same revision, 66,280,502,560 bytes, SHA-256 `e518adb99f77b51317bc97a39c96f521b270d873712c0c060bc7e423a03466fa`. CPU preflight checks its exact unpruned header: 522 BF16 and 13 F32 tensors, full 50-block AdaLN and QKV shapes, no quantization markers. It uses the sibling immutable cache directory <revision>/bf16/ to avoid altering the shared INT8 inventory; default/auto still chooses INT8. Original text encoder and FP16 video / FP32 audio VAEs are used, no Turbo LoRA.

```sh
modal run models/video-002-minimax-h3-tela/app.py --operation singularity-v3 \
  --source reference.png --prompt "$(cat prompt.txt)" --seed 42 --steps 50 --frames 124 --size 864x480 --dit int8
```

The opt-in candidate uses one RTX PRO 6000 in the Asia Southeast (`ap-southeast`) region and a 1,200-second function timeout (native CLI limit 1,050 seconds), no retries, no persistent deployment. Native Euler uses 50 denoise updates, video/audio shift 12/3, CFG 1, FP16 dense attention, full reference tokens, with Spark/Spectral/step/ref caches disabled. A single static reference image is required. The exact output frame count and stream properties, sampled GPU peak, cold-inclusive CLI time, worker asset verification time and SDK wall time are measured separately; engine stdout/stderr is preserved as `tela.log` in the run Volume. The current pinned Tela loader recognizes full, unpruned H3 INT8, but synthesizes a rank-8 AdaLN curve from the original timestep embedding and projects AdaLN weights onto it. This is an intrinsic approximation, so numerical behavior need not match engines that evaluate the original unpruned matrices. Both variants select the same bounded native comparison schedule and record the selected precision, filename, byte count and SHA. The BF16 public metadata/header and layout gate are verified; actual BF16 GPU loading, quality, timing and memory require real GPU acceptance.

CPU-only preflight (no GPU worker invoked):

```sh
modal run models/video-002-minimax-h3-tela/app.py --operation singularity-v3 \
  --seed 42 --steps 50 --frames 124 --size 864x480 --dit int8 --prepare-only
```

Omit source and mask for CPU-only preparation. The subsequent benchmark rechecks cached weights before allocating GPU; it does not re-download the shared checkpoint if present. On native failure, the candidate saves a bounded error receipt and the raw native log to the run Volume where possible, and emits the last 16 KiB of the native log in Modal function logs. Hard container termination can still prevent persistence.


To compare full BF16 with full INT8, use the same reference, prompt, seed, schedule and hardware; change only `--dit bf16` in both CPU-only preflight and render commands. Tela's loader projects the original full BF16 AdaLN onto the same rank-8 curve as the INT8 candidate; this remains an approximation, not raw unpruned BF16 model arithmetic.

### Same-container BF16 warm benchmark (two identical requests)

```sh
modal run models/video-002-minimax-h3-tela/app.py --operation singularity-v3 --dit bf16 \
  --warm-benchmark --source reference.png --prompt "$(cat prompt.txt)" \
  --seed 42 --steps 50 --frames 124 --size 864x480
```

This opt-in path prepares/checks the same immutable BF16 artifact on CPU (SHA once, then verifies size and mtime at the GPU mount) and starts one bounded loopback-only Tela server with native codec preloading requested. Two serial, byte-identical HTTP requests use the same reference and baseline model, precision and sampling flags; no step reuse, sparse attention or LoRA. Native codec residency and prefix/cache behavior are measured, not assumed. The 48 GiB memory request is unchanged, with no explicit upper cap; cgroup current/peak/limit observations and sampled GPU memory are recorded. Both native stage timings, server startup, health/residency before and after generation, MP4 receipts and raw logs are preserved. If codec preloading degrades to disk, the actual residency and reason are reported. The single GPU invocation is limited to 1200 seconds in `ap-southeast`, no retries or permanent server. This path is an experiment until real GPU results and decoded-output comparisons are recorded.
