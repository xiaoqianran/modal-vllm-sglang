# Validation — WanGP native 3D pipeline, 2026-12-29

**Passed one authorized RTX PRO 6000 Blackwell Server Edition run.** No public deployment and no additional GPU run. This is a research-only candidate, not a claim that other asset classes or settings have been accepted.

## Identity

- WanGP 24.11 / MMGP 5.4.0, upstream commit `2f8de1aa48df28b53c6e7b0a775895307c83e584`.
- PyTorch 2.10.0+cu130, Triton 3.6.0, FlashAttention 2.8.3, SageGP 1.0.6, WGPKernels 1.9.0, Transformers 4.54.0, Diffusers 0.36.0, xatlas 0.0.11, fast-simplification 0.2.0. Native vmm_spill allocator installed successfully; driver 620.70.10.
- All 44 cache files (61,616,906,241 bytes) were verified against pinned LFS SHA256 or Git blob ID in 43.842 s on four CPU threads. Cache fingerprint `c05e318206056a20daa10edde381dc7f513aa65505a8465b84634e7239ba535e`.
- Exact Direct3D-V3 1.1 native BF16 repack: 2,004 tensors, 512/1024/1536 prefixes and split decoder modulation keys; SHA256 `58ff4c194972c83b12d3b1b836c32ced535979be126c1c7c39735e4d3736d286`. Upstream conversion and tensor-verification procedure: [prepare_checkpoint.py](https://github.com/deepbeepmeep/WanGP/blob/2f8de1aa48df28b53c6e7b0a775895307c83e584/models/direct3d_v3/prepare_checkpoint.py).
- Input: original synthetic isolated RGBA ceramic vessel, 768×768, SHA256 `4f3ca3c229b034768b90eaa92a75913de72bafb0bd8d0406b2a206e1296ff642`.
- Seed 42; Pixal3D single-image 1536 shape, 12 steps, 500,000 face cap; Direct3D-V3 1024, two 15-step stages, 4M face cap; SUPRA-Tex native 25-step texture completion, 4096 PBR, no texture face cap. BF16 primary models and encoder; original decoder precision unchanged.
- All model weights cached in Volume V2; no model download in GPU execution.

## Actual timings

| Phase | Time (s) | NVML sampled peak (GiB) | Faces |
|---|---:|---:|---:|
| Native session startup | 26.944 | — | — |
| Pixal3D load | 13.691 | — | — |
| Pixal3D geometry | 78.120 | 7.84 | 499,424 |
| Direct3D-V3 load | 4.121 | — | — |
| Direct3D-V3 1.1 refinement | 76.753 | 11.41 | 4,000,000 |
| SUPRA-Tex / Qwen load | 17.336 | — | — |
| SUPRA-Tex 4096 PBR | 247.946 | 14.88 | 3,999,996 |
| **Total function** | **470.645** | **14.88** | **3,999,996** |

Total function includes first-run Triton shape-specific JIT, all CPU processing, and final export before artifact commit; not warm steady-state throughput. Main-process RSS peak 83,580,579,840 bytes (~77.84 GiB), not including all subprocess RSS. GPU telemetry uses 200 ms NVML samples. The full local run including scheduling and verified artifact retrieval took 534.051 s.

For the 4M-face geometry, the native xatlas UV unwrap and packing took approximately **165 seconds** (129 regions in upstream progress logs). This is the largest bottleneck in this run, not GPU capacity. The remaining SUPRA-Tex duration includes material model, texture completion, baking, and other work; these overlap with background UV work and are not separately additive. No CPU algorithm or model precision fallback was introduced. MMGP preload dynamically promoted the active blocks to VRAM, but the entire three-model stack was **not** simultaneously resident: unused earlier weights are released by upstream stages.

## Artifacts

| File | Bytes | SHA256 |
|---|---:|---|
| Native GLB | 185,161,332 | `fa26feef731e1f0a23b9e1e730eb5d55f88137930c218dfa4c73a48598098514` |
| Native preview PNG | 148,823 | `fcdbc7bcfed6006dfa5fe84f65bf632b6edc342e5cbd5f277ce265cd688060e1` |

The private GLB was downloaded and independently re-parsed and hashed: valid embedded 4096×4096 base-color and metallic-roughness maps, 3,999,996 triangles, and preserved object-camera metadata. Preview is native 512×512 RGBA. The preview shows the vase and relief ornaments, but rear geometry and base details remain approximations; this is not proof of exact 3D reconstruction or production-ready topology.

CPU gates passed twice, source/imports/checkpoint contracts verified without simulating CUDA. After GPU execution the exact experiment app was independently verified stopped, owned containers empty, and account-wide container list empty. Cache and private artifacts intentionally preserved. No large weights, generated GLB or preview image are committed here.

## Next experiments (not run)

- Compare 500K / 1M / 4M faces and 2K/4K textures on the same mesh; measure actual visual and geometry deltas before considering lower face limits.
- Consider an isolated CPU UV stage or alternative UV atlas algorithms only after same-input quality/latency validation; no changes to the current baseline.
- Reuse unchanged image layers and downloaded cache; keep the native BF16 baseline pinned.
