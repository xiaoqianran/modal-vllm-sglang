# Native Fast-TRELLIS2 / SageAttention

Independent experimental engine for the TRELLIS.2 family (3d-002). The existing
WanGP native PBR route is unchanged. Source pinned to Archerkattri/fast-trellis2
8641f9e3a30e5e95035ddc4ed7cd6da9adda720d. This is the native unified pipeline,
not an attention patch on WanGP's separate geometry/texturing workflow.

The [same-mesh export UV benchmark](EXPORT-UV.md) is separately opt-in; it does not alter inference or export defaults.

## Select one backend without paying for the other

Use **this same `acceptance.py`** for the pinned Fast-TRELLIS2 runtime. Add `--engine native` (native FlashAttention kernel), `--engine sage` (Sage self-attention), or `--engine ab` (native then Sage in a single loaded process) to **both** the `--phase cpu` and `--phase gpu` commands below. The GPU call rejects mismatched receipts. The original A/B default remains compatible; for one asset use an explicit single engine. These are two attention settings of Fast-TRELLIS2 with original Microsoft weights, not a comparison of two unrelated architectures. [The existing WanGP native implementation](../3d-002-wangp-trellis2/README.md) uses a different runtime and remains a separate entry.

The standard export stays xatlas, remesh enabled and two embedded 4K PBR maps. Sprint3D did not pass the material-quality test and is never enabled by a normal engine choice. To reproduce the experimental UV comparison requires an explicit `--experiment export-uv`; it cannot run under the native attention selector. A rejected experimental candidate must not be promoted on speed alone.

An empty cache previously required 21 files / 16,180,039,256 B across TRELLIS.2-4B, the original sparse-structure decoder and DINOv3. Use only a properly licensed/authorized DINOv3 checkpoint and keep this candidate private. One GPU, 900 s worker + 240 s startup limits, minimum 0, maximum 1, no retries. At $3.39/GPU-hour, 1140 s of GPU time alone would be $1.07; this excludes CPU/RAM/image-build/storage. The local runner writes `<output>.release.json` with the stopped state and container count, including after a failed call. If the client dies, use the printed `APP_ID` to stop/inspect only this test app. The historic A/B exercised both kernels. The Sage-only selector additionally passed a new single-card run; see [measured 1536/4K result](../../docs/3d-acceptance-20270101.md). Native-only has offline selector coverage and the previous paired GPU evidence, not a separate fresh single-mode run.

## Fidelity and reproducibility

- Original Microsoft BF16 flow files, native FP16 decoders, official DINOv3.
- Shared Volume V2, three immutable HF revisions, nine weight SHA256 values.
  RGBA inputs already contain a foreground mask; no RMBG model required.
- 1536 cascade, 98,304 token cap, seed 42, native 12 steps for all samplers,
  nominal 2,000,000-face decimation budget, 4096x4096 base color and
  metallic/roughness maps, PNG export (no lossy WebP).
- Disable low-VRAM stage offload, verify all model parameters on single SM120.
  Both arms use identical settings. Reject automatic resolution reduction.
- Native profile uses FlashAttention; Sage profile changes only final
  1024-flow self-attention, keeps all sampling steps, no forecast/token cache.
  Sage is approximate, so quality parity must be evaluated, not assumed.
- Use six hash-pinned prebuilt Linux cp311 CUDA 13.0 / Torch 2.10 wheels,
  including community CuMesh/FlexGEMM/O-Voxel/nvdiffrast.
  CPU build/import is not proof that SM120 CUDA kernels execute.
- Report load, generation, export, whole-job and Torch peak memory separately.
  Native first / Sage second share resident weights; JIT/cache order is a
  confound for comparing immediate first invocations. No claim of steady-state
  speed without repeated same-condition samples.

## Run

All experiments are private SDK-only. A run without --execute is a local plan.
Use the project's existing CPU download coordinator, then acceptance.py:

    uv run python tools/download_models.py models/3d-002-trellis2-sage/model.candidate.json --execute --workers 4
    uv run python models/3d-002-trellis2-sage/acceptance.py --phase cpu --profile PROFILE --workspace WORKSPACE --image input.png --run-id cpu-check --output cpu.json --execute

Only after explicit GPU approval:

    uv run python models/3d-002-trellis2-sage/acceptance.py --phase gpu --profile PROFILE --workspace WORKSPACE --image input.png --run-id sage-ab --output gpu.json --preflight cpu.json --execute

One single-use PRO6000, 900s worker timeout, no retries, two sequential profiles.
No always-on deployment. The GPU function validates input, cache fingerprint,
environment and dispatch counts. Results are verified private GLBs.
Model weights retain their own licenses (especially DINOv3).

CPU gate on 2026-12-30: verified 21 cached files/16,180,039,256 bytes
(24.222s coordinator), SHA256 checked all nine weight tensors, six prebuilt wheel
installations and dependency consistency passed. FlexGEMM requires a real
CUDA device even at import; CPU gate uses source/API inspection, not CUDA
emulation. GPU kernel imports, behavior, performance and visual quality
remain unverified. No GPU was allocated.

## Single PRO6000 acceptance (2026-12-30)

One single-use NVIDIA RTX PRO 6000 Blackwell Server Edition (95.03 GiB
reported CUDA memory) ran native then Sage in the same resident process.
Identical masked market input (SHA256 077daa7abf63b9fff1255e814d86893cb93b2e94430eed825c905a5269813648),
seed 42, 1536 cascade, 12 steps, 69,323 actual tokens, two 4096x4096 PNG PBR maps.
Six pinned CUDA wheels loaded and both complete GPU paths passed.

| Metric | Native | Sage |
| --- | ---: | ---: |
| Generation (s) | 216.50 | 92.91 |
| GLB postprocess/export (s) | 90.25 | 101.45 |
| Total excluding shared load (s) | 306.76 | 194.36 |
| Raw faces | 51,922,576 | 51,930,020 |
| Exported faces | 1,994,069 | 1,997,231 |
| Peak Torch allocated (GiB) | 53.94 | 53.96 |
| Sage dispatches | 0 | 990 |

Shared model load 64.06s; entire function (including receipt commits) 571.06s.
Observed generation speedup 2.33x; complete GLB speedup 1.58x (36.6% less time).
Both GLBs and source passed local SHA256 verification. Native ran first and
Sage second: initial JIT, allocator and cache state confound attribution.
This is an ordered single-pair observation, not a steady-state benchmark or
proof of lossless output. Structural checks passed; visual parity is unproven.
The export includes mesh remesh/simplification, UV and PBR baking; optimizing
attention alone cannot remove that cost. Keep Sage an opt-in candidate.
The ephemeral test app stopped, and no containers belonging to it remained.
