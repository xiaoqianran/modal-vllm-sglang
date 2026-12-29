# Validation — opt-in Sprint3D GPU UV atlas, 2026-12-29

**One authorized native PRO6000 acceptance passed.** Default remains xatlas until broader asset/close-up quality validation. No second GPU, no public deployment or artifact upload.

## Reproducible method

Same WanGP 24.11 commit `2f8de1aa48df28b53c6e7b0a775895307c83e584`, 44-file verified weight cache `c05e318206056a20daa10edde381dc7f513aa65505a8465b84634e7239ba535e`, same original RGBA fixture SHA256 `4f3ca3c229b034768b90eaa92a75913de72bafb0bd8d0406b2a206e1296ff642`, seed 42; native Pixal3D 1536, BF16 Direct3D-V3 1.1 1024 two 15-step passes, 4M face cap, 25-step SUPRA-Tex 4096 PBR. No decimation change, student model, lower resolution, quantization, or fallback.

The only algorithm change is the native SUPRA-Tex UV provider, opt-in `--uv-backend sprint3d`. It uses [official SUPRA-Tex sprint_uv.py](https://github.com/Supra-3D/SUPRA-Tex/blob/9aa9b3589fd33dfb6ef34230321d4f33ddaa2ab7/supratex/optimizations/sprint_uv.py), commit `9aa9b3589fd33dfb6ef34230321d4f33ddaa2ab7`, exact SHA256 `06dc923afd866650eaca050b1ae80f0c6de8f99c03b0139c546da44ee87341e7`. This is the original imported Sprint3D GPU chart segmentation/projection/overlap verification; its small sequential shelf packer runs on CPU. The new adapter uses the native 3D postprocessor's existing UV result point, **serially after texture diffusion**, so there is no competing concurrent CUDA work. xatlas baseline had CPU UV work running in a child process with some overlap. Both retain WanGP's native mesh merge, material, texture bake, and export algorithms.

Official Python source and two license/notice files are the only image additions, independently SHA-pinned. The existing verified Torch 2.10+cu130 image and all precompiled wheels were reused; incremental source image layer 2.89 s. No additional CUDA extension build. CPU gate: full verified cache/input, 12-triangle cube, exact topology/positions, zero sampled overlap, six charts, no flipped faces, mean stretch1. CPU gate 65.019 s including incremental source image. Real two-triangle GPU smoke 0.892 s also passed with exact topology.

## Real timings (first single run each)

| Phase | Existing xatlas | Sprint3D |
|---|---:|---:|
| Native session startup | 26.944 s | 23.934 s |
| Pixal3D load | 13.691 s | 15.123 s |
| Pixal3D geometry | 78.120 s | 78.529 s |
| Direct3D load | 4.121 s | 4.352 s |
| Direct3D geometry | 76.753 s | 75.111 s |
| SUPRA-Tex load | 17.336 s | 15.226 s |
| SUPRA-Tex PBR stage | 247.946 s | **63.208 s** |
| UV await/unwrap+pack | ~165 s upstream progress | **0.4465 s** adapter total |
| **GPU function** | **470.645 s** | **282.068 s** |

GPU atlas core 0.426961 s, including CPU shelf packing 0.0388 s and final CUDA synchronization. This replaces 165 seconds observed CPU UV wait/packing with ~0.45 seconds in this asset, a very large speedup. Full function is 1.669× faster (40.07% shorter), but not all 188.577 s difference can be attributed to UV: model initialization/transfer, shape, and scheduling conditions vary, and the two UV paths have different concurrency. No hot inference or other mesh benchmark is claimed.

Actual hardware: NVIDIA RTX PRO 6000 Blackwell Server Edition, CUDA 13.0, driver 620.70.10, same official native vmm_spill allocator. Peak NVML sampled GPU used memory ~15.08 GiB vs 14.88 GiB. CPU request 8 cores remained the same. RAM request lowered 128 → 64 GiB (integer request, no explicit hard cap); main-process and process-tree RSS peak 83,236,790,272 bytes (~77.52 GiB), above request, and run succeeded. This proves the observed run could exceed the request, not exact billed usage or all future placements. Whole-container cgroup fields were unavailable, **not zero**; the run's raw current=0 was an unavailable sentinel that is corrected to null in the adapter. Modal CLI app stats provides aggregate call/container counts, not cgroup memory peak.

## Actual artifact and quality comparison

| Metric | xatlas | Sprint3D |
|---|---:|---:|
| Triangles | 3,999,996 | 3,999,996 |
| Ordered triangle position SHA256 | identical | identical |
| Geometric zero-area triangles | 0 | 0 |
| Vertex count after UV seams | 3,441,723 | 2,726,888 |
| UV triangle area sum | 0.103513 | 0.298903 |
| UV zero float32 area triangles | 151,730 | 49 |
| UV area below one 4K texel | 3,725,481 | 2,003,976 |
| Final GLB size | 185,161,332 B | 158,488,436 B |

Full local independent GLB readback verified identical ordered triangle coordinates SHA256 `01cffa769b850757cd546b92eb6ff1002ee9ee5156cbd84d10d3275f7d6e4ba4`, exact bounds, equal surface area 4.589166, camera unchanged, and both embedded maps remain 4096×4096. Atlas provider additionally verified every input triangle index and position against output mapping.

GPU atlas reported **zero overlapping 4K pixel centres**, occupancy 29.89%, 86,654 charts, 61,790 charts of four faces or fewer, 127 projection-flipped faces, mean stretch 1.0398, P99 stretch1.918, max4117.771. This does not prove continuous-space overlap-free UVs. Signed UV area of final GLB is positive for 3,999,800, negative for 147, and zero for 49 faces; the upstream projection-flip count is a different definition. xatlas charts can have different UV winding; signed area alone is not an interchangeable flip metric.

Comparing 102,564 matched triangle-centre texture samples (nearest 4K texel on their respective UVs) yielded average absolute error 1.0114/255 base-color RGB and 0.11246/255 metallic-roughness RGB. Native 512×512 RGBA previews had per-channel MAE [0.329, 0.287, 0.180, 0.000] and were visually nearly identical. These are one asset, one view, and finite sampling, not proof of losslessness at every texel or UV seam. The extremely large number of very small charts and a small number of highly stretched/negative-facing UV triangles are possible close-up and mipmap risks.

New GLB SHA256 `6d37f93978f073442a3678dbcc67f15b51483985c0a7bc1fc0260d1bc6d2ca82`, independently re-hashed after private retrieval. Native preview SHA256 `895f2b507bdf3a69f007816b30bc368aac5363ef8e670f7a1920c39e2ec6716c` (133,983 bytes). No raw GLB/PNG committed. Existing xatlas receipt remains in [baseline validation](VALIDATION-20261229.md).

## Release and conclusion

One actual GPU call returned passed, validated artifacts downloaded. Exact experiment app independently stopped; owned and account-wide container lists empty. Modal app stats reported one successful call, zero failed calls, one container with an error count; final client app-log wait timed out, causality unverified. Not a failed generation or additional attempt, and no OOM observed.

Recommend keeping this fast provider opt-in for now. Validate multiple intricate, thin-shell, and multi-part assets, close-up sampling, UV seams and mips before replacing the production default. Never silently fall back from Sprint3D to xatlas; explicit backend selection preserves the old path.

Independent offline comparison:
```sh
uv run --with numpy python models/3d-001-wangp-pixal3d/compare_glb.py baseline.glb candidate.glb --output compare.json
```
