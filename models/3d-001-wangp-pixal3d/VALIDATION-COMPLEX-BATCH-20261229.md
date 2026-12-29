# Five complex-scene 3D research acceptance (2026-12-29)

The previous single ceramic fixture verified the pipeline technically. This round tested five distinct detailed original generated cutaway/diorama assets to assess shape and material robustness. All 5 GPU calls succeeded, all 5 GLB files were retrieved with verified SHA256, independently parsed, and contained embedded baseColor and metallicRoughness 4096² textures. This is not a same-input A/B comparison and does not prove production-ready geometry or perfect material correspondence.

## Configuration

Exact same pinned VecShape (official FP32 checkpoint, FP16 Linear/autocast, 4096 latents, 50 steps, CFG 5, 512 decoder grid, no optional decimation), Direct3D-V3 1.1 BF16 (512 and 1024 stages, 15 steps each, cap 4M faces), SUPRA-Tex BF16 material and completion (25 steps, dual 4K PBR), original auxiliary decoders and native external mesh alignment, Sprint3D GPU atlas. One RTX PRO 6000 SM120 per function, CPU8, dynamic 64 GiB host memory request without low hard ceiling, seed42, max_containers=1, single_use_containers=True, retries=0. Opt-in static observation K/V with conservative 8 GiB ceiling and version checks. Same preverified 55-file / 80,270,088,510-byte model cache fingerprint as the prior VecShape acceptance. One shared CPU gate per batch, genuine isolated input preprocessing for each exact SHA. Three sequential Apps (1+2+2 calls) due input availability; no model state was reused across containers.

## Actual timings and throughput

GPU worker elapsed seconds exclude external scheduling, image transfer, CPU gate, and post-call artifact downloads. The VecShape column includes subprocess start, official loading, inference, export and exit; native inference alone is separately included below. SUPRA includes silhouette fitting, native 25-step completion, UV and baking.

| Scene | VecShape / native inference | Direct3D | SUPRA-Tex | UV adapter | Whole worker | Peak NVML (GiB) | Output faces |
|---|---:|---:|---:|---:|---:|---:|---:|
| Bookstore | 80.056 / 47.969 | 104.069 | 100.262 | 1.635 | 345.851 | 15.26 | 4,000,000 |
| Café | 66.802 / 39.001 | 86.399 | 84.511 | 0.481 | 293.919 | 15.65 | 4,000,000 |
| Greenhouse | 69.456 / 39.164 | 86.338 | 84.530 | 0.494 | 294.051 | 15.09 | 4,000,000 |
| Workshop | 67.174 / 39.440 | 118.225 | 83.653 | 0.602 | 337.048 | 15.93 | 4,000,000 |
| Market | 61.582 / 37.273 | 65.315 | 74.341 | 0.588 | 252.155 | 15.65 | 3,999,998 |

Total 1,523.026 GPU function seconds (~25m23s), 19,999,998 faces, 841,264,064 bytes of GLBs. Source scene complexity changes mesh/token counts and runtime. The largest stage bottleneck varies; native 50-step VecShape sampling remained approximately 15s. Independent GLB readback and texture decode passed for all five; all 5 original and processed references/preview hashes checked. Three Apps stopped, owned and workspace container lists empty at final verification. Modal reports 5 succeeded / 0 failed calls, 5 containers and 3 container-error counter events (1 per App); the exact causes of these lifecycle counters are not established and are not evidence of generation failure.

## Input alpha contract / actual texture observations

SUPRA-Tex upstream `models/supratex/observation.py` uses trusted alpha >=254 and a 5x5 erosion after image normalization. A visually opaque input may have alpha 252/253 in most foreground pixels and therefore nearly zero accepted observations. The bookstore reference had this issue; native log provided only 17 trusted pixels. It technically generated a mesh but **failed the intended material-faithfulness check**. Geometry remained recognizable while warm wood and colorful books were lost. Do not report success solely from a 4K texture's resolution.

For the next four inputs, the original file was preserved; a separately hashed reference changes only alpha values >=250 to 255. All RGB bytes and lower-alpha values were independently verified unchanged. This is transparent input normalization, not a change to the native trusted threshold or model. The raw full-resolution 5x5 mask count is a precheck; the actual native normalization, resizing, projection and trusted count differ.

| Scene | Raw mask before → after | Native trusted pixels | Native admitted pixels | Observed / total latent cells | Fit IoU |
|---|---:|---:|---:|---:|---:|
| Bookstore (unaltered) | uncorrected | 17 | 17 | 4 / 24,327 | 0.94383 |
| Café | 5 → 1,116,766 | 668,055 | 658,335 | 4,430 / 15,667 | 0.95145 |
| Greenhouse | 0 → 1,054,066 | 620,556 | 577,508 | 7,964 / 19,205 | 0.94889 |
| Workshop | 21 → 1,085,572 | 690,281 | 657,336 | 7,978 / 21,745 | 0.94508 |
| Market | 6 → 982,259 | 563,582 | 542,848 | 6,291 / 17,170 | 0.95114 |

Actual output reference admission in repaired inputs ranges 93.06–98.55% of native trusted pixels, not the percentage of complete geometry observed. Visual inspections: café and market retain stronger source colors but have holes in reconstructed floors; workshop details and greenhouse thin foliage/glass are partly merged. The native preview is one camera view, not proof of watertight topology, physical correctness, complete backsides, or interactive engine readiness. 4M faces also require asset-specific decimation/retopology for real-time use. No repeat or extra GPU was run for the bookstore.

## UV and static K/V findings

For each asset the original ordered triangle positions/topology were checked by GPU atlas adapter; sampled 4K pixel centres report 0 overlaps. Huge chart counts, subpixel overlap, extreme local stretch and geometry defects still merit asset-specific review. Atlas takes 0.48–1.64s on these meshes; not the overall bottleneck.

Static K/V actual hit rate **0% across 5 runs**: each 60 misses and 1,440 bypasses, 0 bytes retained; aggregate 300 misses, 7,200 bypasses, 0 hits. Four diagnostic runs identify 60 `weight_version_unavailable` per sample, with zero budget-related skips, result-guard failures or in-projection weight changes. Native inference-created parameter tensors do not expose normal version counters; prior conservative cache guards refused them instead of assuming MMGP cannot mutate or repack weights. The 8 GiB free-memory budget was available. No performance gain is claimed and no guard is removed. Default remains eager; if pursuing cache below the native residency/ownership layer, establish storage identity lifetime and numerical equality before reusing unversioned weights.

The five original GLBs, native previews, exact-reference SHA and raw receipts are preserved in private storage only. Detailed private JSON/CSV and the reference/preview contact sheet were generated independently; no image or large binary is committed. SUPRA research license plus VecShape FlashVDM notice still apply.
