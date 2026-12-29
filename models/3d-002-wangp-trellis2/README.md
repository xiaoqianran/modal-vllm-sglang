# WanGP TRELLIS.2 native PBR

Private single-GPU benchmark for the upstream `TRELLIS.2 Texture PBR` workflow, not a public web service. Pinned WanGP revision `2f8de1aa48df28b53c6e7b0a775895307c83e584`, Python 3.11, torch 2.10 CUDA 13.0, existing pinned wheel layers. No Direct3D or SUPRA material inference is used. The native texture path does use the shared sparse shape encoder implementation. The benchmark intentionally reuses the already validated WanGP image and shared model cache instead of reinstalling dependencies or re-downloading shared decoders. Native MMGP profile 1 is unchanged; this is not a full-residency claim.

## Single RTX PRO6000 acceptance (2026-12-30)

The same transparent 1254×1254 market fixture, seed 42, full requested 1536 cascade (actual resolution 1536), 12 original sampling steps, shape guidance 7.5, 98,304 token cap, 2M face target, native 1024 texture voxel resolution, dual 4096×4096 PBR maps. Main model checkpoints BF16, decoder dtypes native. CPU verified seven model files by SHA256, sharing cached decoders and DINOv3. No GPU download.

| Metric | Observed |
|---|---:|
| Native session init | 18.67 s |
| Shape load | 9.25 s |
| Shape incl. native mesh finishing | 128.41 s |
| Surface reconstruction (included in shape) | 5.12 s |
| Texture load | 3.19 s |
| Texture incl. native unwrap and bake | 37.71 s |
| Texture diffusion only (progress log) | ~8.8 s |
| GPU function measured total | 204.85 s |
| Torch allocated / reserved peaks | 9.90 / 10.28 GiB |
| Faces | 1,982,033 |
| GLB bytes | 117,684,620 |

Same input, previous resident VecShape + Direct3D + SUPRA + Sprint Atlas route: 212.30 s, 3,999,998 faces, dual 4K. Native TRELLIS saves 7.45 s (3.51%); it produces different geometry and PBR, not a lossless acceleration. Native preview shows a more intact floor on this fixture but less saturated and more approximate material colors. The Torch allocator peaks above are not whole-device NVML peaks and cannot support a direct VRAM comparison. One cold run only; no warm-throughput claim. Three exported artifacts matched their SHA256 on retrieval; the exact test App stopped and both owned/account container lists were empty. First trial was rejected before model loading because the WanGP SDK requires the file basename `wgp_config.json`; corrected and covered by a regression.

## Usage

Use the existing prepared `wangp-vecshape` cache (shared decoder files) and `model.candidate.json` with the repository download helper; do not re-download already prepared caches. The CLI is explicit about workspace and profile. Run CPU first and only allocate GPU after approval.

```powershell
uv run python tools/download_models.py models/3d-002-wangp-trellis2/model.candidate.json --execute
uv run python models/3d-002-wangp-trellis2/acceptance.py --phase cpu --profile PROFILE --workspace WORKSPACE --run-id cpu-check --image reference.png --output cpu.json --execute
uv run python models/3d-002-wangp-trellis2/acceptance.py --phase gpu --profile PROFILE --workspace WORKSPACE --run-id gpu-check --image reference.png --preflight cpu.json --output gpu.json --execute
```

GPU: one RTX PRO6000, 8 CPU, 32–64 GiB memory range, 900 second function timeout, no automatic retry, min containers zero. Keep results private until upstream model and code licenses have been checked. Future speed work should isolate high-resolution shape token count, native MMGP residency, reusable compilation cache and GPU mesh finishing; no unvalidated speed estimate.
