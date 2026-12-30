# Same-mesh export UV experiment (opt-in)

The existing Sage/native benchmark and production exporter do **not** change.
Use `acceptance.py --experiment export-uv` to run one Sage generation and compare
two exporters on its **same remeshed geometry and PBR attribute volume**.

## Why this stage

Historical PRO6000 market scene: Sage generation 92.91 s; the following model-output-to-GLB stage 101.45 s.
In its CuMesh/xatlas progress log, 117,981 clusters took approximately 6 s to add,
38 s chart computation, 3 s chart packing and 1 s output gathering. These are
whole-second progress indicators, not synchronized stage measurements or a
guarantee of 48 s savings. A 4M-face **different**, WanGP/SUPRA asset had a
0.4465 s Sprint atlas; see [the previous validation](../3d-001-wangp-pixal3d/VALIDATION-SPRINT-UV-20261229.md).
Neither figure proves speed or texture fidelity on TRELLIS.

## Controlled experiment

1. On CPU verify the existing shared weight inventory and lock digests; verify the
   installed O-Voxel postprocessor source digest, the six pinned binary wheels,
   pinned Sprint UV source and license; run the no-GPU cube topology/UV fixture.
2. With separate consent, run **one** private RTX PRO 6000 function, one input,
   seed fixed, Sage only, 1536 cascade, 12 steps/stage, no model offload or reuse
   of previous inference. Same original BVH + band-1 dual-contouring remesh +
   projection 0.9 + 2M triangle budget. CuMesh's default degenerate-face cleanup
   precedes the immutable canonical mesh/normal snapshot for both variants.
3. First run CuMesh charting + xatlas, then Sprint's GPU planar atlas (including
   its CPU shelf pack). Both bake from the identical source using 4K rasterization,
   batched original-surface BVH projection, trilinear PBR sampling, original
   four OpenCV Telea fills and lossless two-texture PNG GLB export. No GPU work
   is hidden behind a silent fallback; exceptions retain the failed stage.
4. Per arm measure GPU-synchronized wall time for UV, raster, reprojection,
   trilinear PBR, transfers, inpaint, mesh build, GLB writing. Shared geometry is
   measured once. Compare **shared time + arm wall time**, not the sum of two
   independent complete generations. Readback, quality analysis and Volume
   commits are outside per-arm timings, inside full worker time. A single ordered
   pair may include allocator/first-kernel and OS-cache effects; reverse order
   and repeat on other assets before generalizing or changing a default.
5. Read each final GLB; require both maps 4096² and prove lossless PNG pixels
   equal the baked arrays; validate indices/positions, triangle orientation and
   mapping. Sprint must preserve the exact canonical faces and indexed vertex
   positions and report zero sampled overlapping texels. Probe up to 60,000
   oriented canonical triangles at four bilinear samples each, excluding
   ambiguous coincident duplicates. Compute **separate** RGBA and roughness /
   metallic channel MAE and P95. Reject if any channel MAE >3 or P95 >12 (0–255),
   coverage of matching faces <99.9%, or insufficient matched samples. These are
   experiment acceptance thresholds, not perceptual guarantees; texture coverage,
   UV seam dilation, small features and mipmaps need visual inspection under
   several lights before promoting the candidate. Inspect failure receipts rather
   than publishing an unvalidated fast path.

## CPU validation (2026-12-30, huaianer)

11 local regressions passed. On a previously accepted 1,997,231-face GLB, both
4K PNG maps survived pixel readback exactly; flipping one roughness pixel was
rejected. CPU-only Modal app `ap-yM044i36PtVaEfPZEVfyh7`, call
`fc-01MB1GWFT9FJ6Y2M6ZK5ZXCCH9`: 9/9 weight hashes, pinned O-Voxel source, CPU
cube 12 faces, six charts, zero measured overlaps or flips, original indexed
geometry preserved. New image layers 2.18 + 1.78 = 3.96 s build time; app
lifetime 168 s including full weight verification. Receipt SHA-256
`1b46bdb167189c7921e43ff293f33226835b84f43eebd49bdc6adeee95ea5926`.
App stopped; owned running containers 0. Candidate GPU speed/fidelity unmeasured.

## Execution

Use the existing Python environment with the project Modal SDK. Substitute the
actual image path, workspace, timestamp and outputs; files must not exist already.
Dropping `--execute` prints the plan without allocation. Existing attention gate
receipts are intentionally ineligible for the GPU export experiment.

```text
python acceptance.py --experiment export-uv --phase cpu --profile huaianer --workspace huaianer --image market.png --run-id export-cpu-UNIQUE --output cpu.json --execute
python acceptance.py --experiment export-uv --phase gpu --profile huaianer --workspace huaianer --image market.png --run-id export-gpu-UNIQUE --output gpu.json --preflight cpu.json --execute
```

The second command is a new paid run: no retry, max one GPU container, worker
timeout 900 s, scale to zero. CPU/GPU runtime, image startup, storage and possible
regional premiums are distinct costs. It writes a private receipt and GLBs in the
existing Volume and downloads SHA-checked artifacts; a rejected numerical
candidate exits nonzero **after** preserving both outputs. No public image, HTTP
service, weights or generated asset is published.

[Upstream Microsoft TRELLIS.2](https://github.com/microsoft/TRELLIS.2) ·
[Fast-TRELLIS2](https://github.com/Archerkattri/fast-trellis2) ·
[CuMesh](https://github.com/JeffreyXiang/CuMesh).
The adapter tracks the installed, SHA-pinned O-Voxel wheel's actual batched BVH
helper, not just upstream Git HEAD. Source license: [EXPORT-NOTICE](EXPORT-NOTICE.txt).

## Market UV comparison, 2026-12-30

One PRO 6000, one 1536 Sage generation (176.79 s), identical 1,998,913
triangles, 4096² PNG maps and zero missing triangles. Same-mesh trial
uvpair-market-1230 on baa0036. Timings below include 10.95 s shared work
once in each standalone export estimate.

| Seconds | xatlas | Sprint3D |
| --- | ---: | ---: |
| UV | 30.19 | 0.57 |
| Telea | 19.20 | 19.13 |
| Encode/write | 10.11 | 10.04 |
| Export | 73.20 | 42.51 |

Sprint3D failed the material gate. Covered texels fell from 35.04% to 27.63%.
At 59,945 matched triangles with four probes per triangle, red MAE was
5.82/255 and p95 was 23.78/255. Roughness MAE was 4.35/255 and p95 was
18.67/255. Limits remain 3 and 12. This measures disagreement with xatlas.
Neither layout is ground truth. Keep the comparison opt-in.

## Parallel xatlas bake

Use the two commands above with --experiment export-xatlas and fresh output
names for both CPU and GPU. The original export-uv experiment remains serial.
This option uses one Sage pass, CuMesh/xatlas and four concurrent independent
OpenCV Telea calls. The color radius stays 3 and alpha, roughness and
metallic stay at 1. The baked PNGs must decode exactly and no canonical
faces may be missing. A single arm does not measure between-layout error.

On PC2 a synthetic 4096² mask with 16-pixel tiles and random channel inputs
(seed 42) took 15.19 s serial and 9.25 s parallel with OpenCV 5.1.0.
Both outputs were byte-identical. This local timing excludes GLB encoding.

PRO 6000 run parallel-market-gpu-1230 passed readback and geometry checks.
The 1,872,384 faces all survived. Both 4096² maps were pixel-exact after PNG
readback. The local file SHA-256 matched the receipt. Telea took 11.93 s,
UV took 152.19 s and export took 201.36 s. This independent generation
had 67,663 tokens versus 69,323 previously despite identical seed and input.
Do not infer a paired speedup or output equality from these different meshes.
The UV time dominates. Keep this option experimental.
