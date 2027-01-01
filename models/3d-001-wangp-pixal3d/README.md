# WanGP VecShape or Pixal3D → Direct3D-V3 1.1 → SUPRA-Tex

Private research-only candidate, not a production service. See [real single PRO6000 acceptance](VALIDATION-20261229.md). WanGP source is fixed at `2f8de1aa48df28b53c6e7b0a775895307c83e584` (24.11). The SUPRA-Tex material estimator uses Qwen research weights; check upstream license before any commercial use.

For the alternative Pixal3D route the native SDK runs a single Pixal3D task with Direct3D-V3 as its spatial postprocessor and SUPRA-Tex as its temporal postprocessor. This is important because WanGP carries the source object camera through the integrated mesh pipeline. No custom geometry, voxelization, decimation, UV unwrap, or texturing algorithms are introduced. No precision downgrade or network download is allowed at GPU time. Primary transformers and Qwen encoder use BF16, shared native TRELLIS.2 decoders remain upstream FP16, and native math can select FP32 where the source requires.

Default CLI candidate: VecShape → Direct3D 512/1024 BF16 → SUPRA-Tex 4K PBR with the Sprint3D GPU atlas and strict all-stage CUDA-weight residency within one job. See [residency, memory bounds and validation](RESIDENCY.md); this policy has passed one [same-input PRO6000 run](VALIDATION-RESIDENT-20261230.md). Choose `--residency staged` for the GPU-validated offload baseline; choose `--shape-backend pixal3d --residency staged --uv-backend xatlas` for the original Pixal path.

- `model.candidate.json` pins four exact Hugging Face snapshots and allowed files.
- `weight-lock.json` records the upstream SHA256 LFS object hashes and Git blob IDs.
- `acceptance.py` uses the project's common Modal image/Volume V2 utility, latest uv and WanGP's Python 3.11, PyTorch 2.10 CUDA 13.0 ABI.
- Native precompiled FlashAttention/WGPKernels/SageGP wheels are pinned with GitHub release SHA256.
- CPU preflight only validates dependencies, source, cache, BF16 checkpoint header and input. It cannot load the full upstream WanGP session because the module requires a CUDA device on import.
- `weights_audit.py` performs a streaming CPU hash check.
- On GPU, exact phases are timed with CUDA synchronization, and the final GLB must have geometry and embedded 4096² base-color and metallic/roughness maps. Pixal3D preserves its source camera; VecShape uses native external-mesh silhouette fit. The staged gallery path saves WanGP's own PNG; the resident direct-handler path uses the same native preview renderer and PNG writer on its textured mesh. Both paths validate and hash the GLB and 512² preview. The per-run private receipt records actual data.

Usage (an authorized Modal profile, a separate local reference and receipt):

```powershell
$env:PYTHONUTF8='1'
uv run python tools/download_models.py models/3d-001-wangp-pixal3d/model.vecshape.candidate.json --execute
uv run python models/3d-001-wangp-pixal3d/weights_audit.py --shape-backend vecshape --profile YOUR_PROFILE --workspace YOUR_WORKSPACE --run-id weight-check --output weights.json --execute
uv run python models/3d-001-wangp-pixal3d/acceptance.py --profile YOUR_PROFILE --workspace YOUR_WORKSPACE --image REF.png --run-id cpu-check --output cpu.json --academic-research --execute
# Only after a successful CPU gate and explicit GPU validation authorization:
uv run python models/3d-001-wangp-pixal3d/acceptance.py --phase gpu --profile YOUR_PROFILE --workspace YOUR_WORKSPACE --image REF.png --run-id one-gpu --output gpu.json --preflight cpu.json --weights-audit weights.json --academic-research --execute
```

### Optional finest Direct3D-V3 1.1 geometry (not yet GPU accepted)

`--direct3d-level 1536` adds the third native geometry pass. Keep the **same flag on the CPU gate and GPU call** above. An old 1024 receipt cannot authorize 1536. The default stays 512 → 1024; the highest setting is 512 → 1024 → 1536, with 15 steps per pass. This is not a change to VecShape's grid, SUPRA's 4K textures, or the final face budget. It is **not** an image-only Direct3D generator: the refiner consumes the coarse mesh and matching object image. For VecShape, the receipt identifies that intermediate mesh by SHA256; compare refiners only when both the input image and coarse mesh match.

- [Pinned native WanGP bridge](https://github.com/deepbeepmeep/WanGP/blob/2f8de1aa48df28b53c6e7b0a775895307c83e584/postprocessing/direct3d_refiner/wgp_bridge.py) accepts the level; [native cascade](https://github.com/deepbeepmeep/WanGP/blob/2f8de1aa48df28b53c6e7b0a775895307c83e584/models/direct3d_v3/direct3d_v3_main.py) assigns the third denoiser to `transformer3`. One 9,125,710,262-byte BF16 checkpoint contains all three stages, SHA256 `58ff4c194972c83b12d3b1b836c32ced535979be126c1c7c39735e4d3736d286`. No separate 1536 weights.
- The on-card admission estimate includes all third-stage tensors when requested, reserves 16 GiB for activations, and verifies actual CUDA residency. This does **not** prove every 1536 input fits. Explicit OOM or failure to preserve residency is a failed candidate, never a silent 1024 downgrade. The native surface extraction callback records the completed resolution sequence; lost/reordered stages reject the result.
- Cold cache: full VecShape workflow lock is 55 files, 80,270,088,510 bytes. The shared cache also supports the historical Pixal path, so this download is larger than the weights actively resident. Don't refill a matching cache. Image contains prebuilt CUDA extensions; sparse JIT may still run on the first real input. Download/build run on CPU, never a GPU download fallback. Model restrictions are unchanged; don't claim academic rights on behalf of an operator.
- One GPU function, 8 vCPU, 64 GiB host-memory request for Sprint3D, 900 s worker timeout plus 240 s startup limit, no retry, no geography pin. At a hypothetical $3.39/GPU-hour, 1140 s of GPU use would cost $1.07 for GPU alone (not a bill ceiling; CPU, RAM, build and storage are separate). Last 1024 acceptance: 212.30 s function, 63.80 GiB peak on one market image. No measured 1536 time, memory, or quality yet.
- The local runner cancels failed calls and independently checks its exact App after the SDK context exits. Keep `<output>.release.json`: only `state=stopped` **and** an empty owned-container list verifies release. If the client dies abruptly, use its printed `APP_ID` to stop and verify that exact App from another process. Never retry automatically.

### Independent 1536 geometric refinement (no material weights)

For a fair refiner comparison use the **same already-coarse GLB and its matching transparent reference image**. The geometry-only CLI is separate from the preceding chain: it downloads neither VecShape, SUPRA-Tex, Qwen, nor background-removal checkpoints. The two exact BF16 weights plus three license/notice files occupy **10,806,966,956 bytes**. Native 1.1 geometry uses original 15 steps at each 512/1024/1536 stage, CFG 4, 180,000 token cap and native four-million-face target. The original coordinate frame is retained; input/output mesh counts and bounds are measured. A material-free GLB is not a PBR artifact. [Standalone geometry 1536 single-card acceptance](../../docs/3d-acceptance-20270101.md) passed; this is not an end-to-end 1536 SUPRA-texturing acceptance.

```powershell
# Set/verify the selected profile and shared V2 Volume before download.
uv run python tools/download_models.py models/3d-001-wangp-pixal3d/model.direct3d.candidate.json --execute
uv run python models/3d-001-wangp-pixal3d/direct3d_geometry.py --phase cpu --profile PROFILE --workspace WORKSPACE --image REF.png --mesh coarse.glb --run-id geom-cpu --output cpu.json --execute
# Once the CPU gate succeeds and one GPU invocation is approved:
uv run python models/3d-001-wangp-pixal3d/direct3d_geometry.py --phase gpu --profile PROFILE --workspace WORKSPACE --image REF.png --mesh coarse.glb --run-id geom-gpu --output gpu.json --preflight cpu.json --execute
```

CPU gate binds both input hashes, native mesh loaded on CPU, full checkpoint SHA audit and precompiled image ID to the GPU invocation. Local RPC receipts are plain JSON and do not require PyTorch on the control-plane PC. Default single SM120 RTX PRO6000; explicit `--gpu L40S --ram-gib 16` has passed a separate SM89 run of the same 1536 BF16 geometry-only workload. Use the identical flags on both CPU gate and GPU phase. Both are limited to 900s function timeout, 240s startup, retries 0, min/max 0/1, hard host RAM cap 64 GiB. L40S measured sampled cgroup peak 22.92 GiB; 16 GiB is the dynamic soft request, not a proven sufficient hard limit. See [the measured Ada result](../../docs/3d-l40s-candidates.md). Verified GPU-resident weights are mandatory; no material generation, precision downgrade, or stage skipping. Use one private geometry receipt and the exact run's release sidecar. Neither unchanged geometry topology nor identical source bounds are presumed after deliberate refinement.

### GPU UV atlas

See the [real Sprint3D UV-only acceptance](VALIDATION-SPRINT-UV-20261229.md). Add `--uv-backend sprint3d` to **both** the CPU preflight and GPU acceptance commands. Sprint3D is selected by default; choose the previous CPU atlas explicitly with `--uv-backend xatlas`. The Sprint3D candidate uses a 64 GiB host RAM request, preserves all model steps/resolutions, verifies exact geometry topology and no overlapping 4K pixel centres, and fails closed rather than falling back. Its source-only incremental image layer does not introduce another model or kernel installation. Optional offline comparison uses `compare_glb.py` as documented in the acceptance report.

### Official VecShape geometry

See [single-PRO6000 VecShape acceptance](VALIDATION-VECSHAPE-20261229.md). The official VecShape repository and model revisions are pinned. Preserve native 4096 latents, 50 steps, guidance 5, 512 grid, no simplification, and FP16 autocast with the original FP32 weights. It runs in an isolated process so its Transformers 4.57 and scikit-image 0.25 dependencies do not replace the verified WanGP ABI. The native mesh postprocessing API estimates image-to-mesh camera placement instead of reusing or fabricating a Pixal3D camera. The Direct3D and SUPRA-Tex settings are unchanged, and both native mesh paths remain available.

Cache and compatibility details:

- Download `model.vecshape.candidate.json` instead of `model.candidate.json`. The six pinned source snapshots include the existing shared WanGP models so the same account can compare Pixal3D without downloading them twice.
- Pass `--shape-backend vecshape` to the weights audit, CPU preflight and GPU acceptance. Use `--uv-backend sprint3d` in both acceptance phases for the measured GPU-atlas route.
- VecShape's MIT original code and checkpoint do not eliminate the separate Tencent Hunyuan FlashVDM license on its derived region-attention and grid code; respect that NOTICE and the SUPRA-Tex material research license.

The candidate remains a private, bounded SDK experiment, not a deployed HTTP endpoint. No always-on GPU and no automatic retry.

### Serial multi-image acceptance

`batch_acceptance.py` accepts a JSON list of 1–5 entries, each with a unique `id`, `path`, and exact `sha256`. Run a shared `--phase preflight` first, then pass its receipt and the matching weight audit to `--phase gpu`, with explicit `--academic-research --execute`. The CPU gate runs actual VecShape preprocessing on every frozen image while auditing model imports and headers once. The batch entry explicitly keeps the tested `staged` residency policy even though the single-image CLI now defaults to resident. One App runs individual calls serially, with a fresh single-use PRO6000 container per image; it stops allocating further calls after a failure. No auto retry or cross-image model-state caching. Native preview, reference, GLB and receipt are individually hashed. See [five-scene real acceptance](VALIDATION-COMPLEX-BATCH-20261229.md) for quality limits and alpha input contract.

Use `--supra-static-kv` only as an explicit experimental option: it did not produce cache hits in five real runs with this WanGP/MMGP lifecycle. The safe default is still native eager sampling.
