# VecShape → Direct3D-V3 1.1 → SUPRA-Tex + Sprint GPU UV

## Reproducibility

Single authorized RTX PRO 6000 Blackwell Server Edition, actual SM120, 95.59 GiB reported VRAM, CUDA 13.0, driver 620.70.10. Modal workspace huaianer/main, CPU8, RAM request 65,536 MiB with no low hard limit, one GPU function, timeout 1500s, retries 0. GPU App `ap-Cyemp9o6OT0j7oBphg7hN9`, call `fc-01MB14M6K11ZXSE5H0Y7VQJPCX`. App stats: 1 successful call, 0 failures, 1 container, 0 container errors; app stopped, owned and workspace container lists empty. Private storage/SDK only. No public service. GPU output retrieved through the authorized Volume V2.

Same original 768² RGBA vase fixture and seed 42 as prior Pixal3D acceptance, input SHA256 `4f3ca3c229b034768b90eaa92a75913de72bafb0bd8d0406b2a206e1296ff642`.

- [VecShape source](https://github.com/DreamTechAI/VecShape/tree/d92b1cb522ff1b5979ffd671cdbc343807f21bc4), model `wushuang98/VecShape@91ce3b055dd3564e5db9f519e5a63195ce640050`, DINOv2-large `facebook/dinov2-large@47b73eefe95e8d44ec3623f8890bd894b6ea2d6c`.
- 55 files / 80,270,088,510 bytes, full independent streaming SHA-256 / Git blob audit 39.848s, fingerprint `af299eb85979bb8dcbdc5c9e31319b62114b0783ce5e42edb25fc1b79fa54958`. CPU download with 8 workers took 143.745s client wall time including setup and publication. Shared original WanGP weights are included for reuse; no Pixal3D model is loaded in this run.
- CPU gate total 232.698s, including fresh account image build. Native Python 3.11.18/Torch 2.10.0+cu130/FlashAttention 2.8.3 are valid per package minimums (not the README's recommended Python3.12/Torch2.14.1). CPU isolated wheels layer 9.93s. Verified all 658 DiT and 326 decoder F32 tensor keys/shapes, DINOv2 config, input preprocessing, SHA, and real CPU Atlas fixture; actual FA2 CUDA smoke verified on GPU. No compiled CUDA work on GPU other than normal WanGP Triton JIT.
- Native VecShape defaults: 4096 latents, 50 steps, CFG5, seed42, 512 grid, no optional decimation, original FP32 norm/decoder checkpoint and native FP16 DiT linears/autocast. No substitution of VecShape quantization or sampling. Direct3D-V3 1.1 BF16 512+1024 15 steps each, cap4M; SUPRA BF16 completion/material model/Qwen encoder 25 steps, 4K PBR; native auxiliary decoders retain upstream precision. Original host/GPU loading lifecycle retained.
- VecShape sub-process exits before WanGP allocator init; native gallery postprocessing selects profile0 AutoRAM_AutoVRAM. The prior Pixal3D baseline uses profile1; measured end-to-end route comparison, not a same-profile causal experiment.

## Actual timing

| Stage | seconds | Evidence |
|---|---:|---|
| VecShape official model load | 11.697 | from_pretrained CPU weights and device selection |
| VecShape official full inference | 35.800 | includes lazy DINOv2, 50 native steps, decode, extraction, mesh cleanup |
| • 50 DiT steps (within above) | ~14.8 | 3.38 it/s native tqdm |
| • SurfaceGrid.sample (within above) | 3.191 | GPU query grid |
| • SurfaceGrid.extract (within above) | 1.031 | CPU marching cubes |
| OBJ export | 2.546 | native |
| VecShape whole child process | 60.880 | including interpreter imports, load, inference, export and exit |
| WanGP init | 19.404 | excluding previous VecShape process |
| Direct3D loading | 3.050 | native BF16 |
| Direct3D geometry | 43.168 | 2 stages, 4M faces |
| SUPRA-Tex loading | 11.674 | native BF16 |
| SUPRA-Tex PBR | 77.322 | includes fitting, 25step completion, UV and bake |
| • silhouette fitting (within above) | 6.190 | IoU 0.931463, yaw 0°, pitch 11.25°, FOV30° |
| • Sprint UV core (within above) | 0.3813 | 4M faces, GPU segmentation, CPU shelf-pack ~0.0034s |
| • Sprint UV adapter (within above) | 0.4168 | exact topology/positions checked |
| **GPU function timer** | **228.066** | full worker elapsed excluding initial external scheduling and final local download |
| Full PC2 client wall time | 304.608 | allocation, execution, release, transfer |

Peak sampled NVML: VecShape 10.02 GiB; Direct3D 8.52 GiB; SUPRA 15.68 GiB. Whole process/tree RSS peak 54.35 GiB. Container cgroup peak unavailable (null); RSS not actual billing receipt. No all-model GPU residency claim. AutoRAM_AutoVRAM dynamically pinned all 25 Direct3D 1024 blocks and all 62 SUPRA transformer blocks during the relevant workloads.

## Asset and quality

- Raw VecShape output: 2,064,990 triangles and 1,032,361 vertices, no optional simplification.
- Refined and textured GLB: 4,000,000 triangles, baseColor and metallicRoughness textures 4096², 136,668,572 bytes; SHA256 `c58b868fbf626944ee355d340a3009ec861597f9538cc5856f68d562daf56569` verified independently after download and GLB re-parse.
- Native RGBA512² preview: 131,601 bytes, SHA256 `d045c96e67c6f5021d2f183cf67685d3d262ab82b41695ede4b849515eb75fe9`, independent PNG load.
- Native external geometry camera fitting: 0.931463 silhouette IoU on reduced-mesh 384² search, 476,835/483,310 trusted object pixels admitted (~98.66%); not a complete-object visibility or original camera guarantee.
- Atlas: 4,820 charts, 57.14% occupied, mean stretch 1.0055, P99 1.097, 2 projected flipped faces, zero overlapping 4K pixel centres, exact ordered topology/positions preserved. Sub-texel overlap/other assets/close-ups not proven.
- Visually, VecShape correctly has two handles, a more symmetric body, and smoother coherent UV charts; the Pixal3D baseline adds a third rear handle and tilts the mouth. VecShape still alters the foot geometry and slightly misaligns lip ornament. One native preview pose, no claim of universal fidelity or lossless single-view 3D reconstruction.

Prior same-fixture Pixal3D + Sprint run: 282.068s full function, 15.08 GiB peak GPU, 77.52 GiB process-tree RSS, 86,654 charts, 29.89% atlas occupancy, 158,488,436 B GLB. VecShape route ~19.1% shorter, lower sampled RSS, larger atlas coverage. Different native loading profile and geometry confound strict causal comparisons; do not generalize speed or quality rankings across input objects.

VecShape code: original MIT license, adapted region-attention/grid explicitly retain Tencent Hunyuan FlashVDM community license (EU/UK/South Korea excluded). SUPRA-Tex material stage Qwen Research License. This candidate is research-only.
