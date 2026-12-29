# Same-market strict GPU-resident acceptance (2026-12-30)

Private bounded research test. Code tested: `4c8193f1c553273ce40b43706abb58f280b9ba35`. Pinned WanGP 24.11, VecShape, Sprint3D and checkpoint locks unchanged. Modal SDK 1.7.1; RTX PRO 6000 Blackwell Server Edition SM120, CUDA 13.0, driver 620.70.10, 95.59 GiB physical VRAM; 8 CPUs/64 GiB requested RAM, dynamic RAM permitted. CPU gate + 55-file audit (80,270,088,510 bytes) matched fingerprint `af299eb85979bb8dcbdc5c9e31319b62114b0783ce5e42edb25fc1b79fa54958`. 61 local CPU tests passed; no automatic GPU retry.

**Failure prerequisite:** the first approved resident run (prior main ea0ea27) reached 3,358,260-face VecShape and both native loads, then failed because NVML process IDs were not attributable through container procfs (physical peak 62.61 GiB; not OOM). Owned App stopped. Candidate 4c8193f fixes this without treating a numeric local PID as a host PID; requires fresh nonce, exact CPU-meta/real CUDA inventory, native child allocator, identical CUDA/driver GPU UUID and device-wide memory lower bounds, alongside parent model/LoRA/offload checks. It was then separately authorized for one new GPU invocation.

## End-to-end result

Exact same 1254×1254 alpha-repaired market PNG: SHA-256 `077daa7abf63b9fff1255e814d86893cb93b2e94430eed825c905a5269813648`. Seed 42, VecShape 4096 latents/50 steps/CFG 5/512 grid, Direct3D-V3 1.1 BF16 512+1024/15+15 steps, SUPRA-Tex 25 steps/4K base-color and metallic/roughness, Sprint3D atlas unchanged.

| Metric | Staged | Strict resident |
| --- | ---: | ---: |
| Work function total | 252.155s | 212.299s |
| VecShape native inference | 37.273s | 36.484s |
| VecShape model load | 10.718s | 5.867s |
| Shape file export | OBJ 4.108s | PLY 0.472s |
| Direct3D native geometry | 65.315s | 64.504s |
| SUPRA-Tex PBR native | 74.341s | 66.203s |
| GPU UV atlas adapter | 0.588s | 0.552s |
| True concurrent shape inference/native model load | sequential | 21.714s |
| Device NVML peak | 15.65 GiB | **63.80 GiB** |
| Parent RSS peak | 54.47 GiB | 54.64 GiB |
| Process tree summed RSS peak | 54.47 GiB | 63.94 GiB |

Single-run wall saving **39.857s (15.81%; 1.188× speed)**, not a statistical estimate. Direct3D/SUPRA full-load-to-resident intervals 3.926s/17.788s; not additive with concurrent shape inference. Work-function total excludes external App startup, final digest/commit/readback, and download; the two cases were executed on different physical PRO6000 instances, not a controlled same-device A/B. Old staged optional K/V experiment observed 0 hits; new default K/V disabled. Do not attribute every difference to GPU residency or infer hot batch throughput. 69 cold Triton compile/tune records reported 34.586s summed internal durations (not necessarily distinct critical-path seconds); precompiled wheels do not eliminate all JIT. Parent/child RSS can count shared pages twice, not a billed-memory figure.

## Strict co-residency evidence

All three gates (before refinement, after geometry, after texturing):
- Parent registered CUDA deduplicated storage invariant at 45,516,025,144 B, plus separately checked native adapter 128 groups (67,108,864 B) and CUDA material embedding.
- Child's exact model tensors invariant at 11,126,473,892 B, native PyTorch allocated 11,157,405,696 B / reserved 11,228,151,808 B. Fresh probe each gate from live same-PID/parent; CUDA UUID matched both processes and driver. Per-PID NVML attribution explicitly **unavailable**; never substitute whole-device bytes for process bytes.
- MMGP spill and driver spill = 0 at every gate. Device-wide used/free: 54.30/40.73 GiB, 61.44/33.59 GiB, 63.24/31.79 GiB respectively. Device peak 68,507,860,992 B; peak headroom 31.79 GiB. Registration inventory alone is not activation memory. Still only one job; no promise of weights across containers.

## Artifact and fidelity gates

All three payloads read back to PC2 and validated SHA-256 independently; GLB 162,545,948 B / SHA-256 `2a8ebd030132bb2299d3259548926f2d6b6d4a1de4ac4e8eb9c722d6184c85f4`; preview PNG 259,082 B / SHA-256 `0109d200ebf297ad775f440f962bf0aeffb5b58ce7c84cae2568aada4f916a03` and reference SHA above.

- 3,358,260 → 4,000,000 → 3,999,998 triangles; two 4096×4096 embedded PBR maps. Ordered triangle-corner coordinate SHA-256 exactly identical to staged `6de400277d462f10ed5b901168c7795d8385ab9deda8d38e4c7ae7fb314c0db3`; identical bounds and surface area 21.9317371386, zero geometric degenerate faces. Both VecShape GLBs omit Pixal-native camera metadata; silhouette fit exactly same IoU 0.9511415525 and yaw/pitch/distance. Native offline `compare_glb.py` read/summarize/surface routines were used with the Pixal-camera presence requirement disabled for these two fitted-camera inputs only.
- GPU atlas reports zero overlapping sampled texels and exact topology/positions. UV charts and seam vertices are not bit-identical (2,583,250→2,583,355); no claim of identical GLB or texture bytes. At 102,565 corresponding triangle-centroid samples, base-color RGB MAE 0.663/255 and metallic/roughness RGB MAE 0.0325/255.
- 512×512 native preview: MAE 0.102/255, PSNR 56.99 dB, 80.51% exact RGB pixels. Side-by-side visual review showed no discernible change in roofing, lanterns, stalls, chairs or colors at that angle; not an exhaustive view-dependent or future-input quality guarantee.

## Release

One corrected GPU invocation, no retries; App `ap-blfigm6DFkBXdyUSp6B07o`; function `fu-MaOYlSFlQ6TJIdx9o5hoAX`; call `fc-01MB1A25H861W9C5KBW41ERTJF`. CPU gate stopped; GPU App independently stopped (00:31:49 UTC+08); owned containers [] and account containers [] observed; existing model-store V2 retained, no temporary Volume. All GPU work completed before download and comparison. Billing not directly measured. Raw logs/manifest/failure and final receipts preserved separately, not part of model source.
