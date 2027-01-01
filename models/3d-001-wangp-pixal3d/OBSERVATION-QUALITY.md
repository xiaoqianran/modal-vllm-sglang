# SUPRA-Tex stage contracts for reference material fidelity (2027-01-01)

Status: CPU-only prototype, **not enabled** in any Modal runtime or ComfyUI workflow.
No model weights downloaded, no new GPU inference. This concerns visibility/color
leakage; it is not evidence that such leakage caused Kandinsky's dark raw prediction.

## Where the problems occur

Single image transport mixes illumination, surface reflectance, shape, exposure,
and viewpoint-dependent specular terms. Even a perfect forward render from one
camera does not determine unseen geometry/material or a unique albedo. Our fixed
Kandinsky diagnostics demonstrate an upstream texture prediction mismatch for one
robot, not a universal GPU/attention bug. The side/back are unanswered by its
reference. Copying reference RGB into base color after texture diffusion is an
appearance repair, not physical reflectance recovery.

Three interfaces must be tested separately:

1. **Geometry/camera**: preserve original RGBA with exact crop/scale, calibrated
   camera/positive camera-z (not Euclidean distance), orientation and depth;
   include foreground silhouette IoU, overlap both directions, and local depth
   residual. A symmetric silhouette can fit a wrong pose.
2. **Observed material and unseen completion**: estimate de-lit albedo,
   metallic, roughness separately; project only trustworthy visible surfaces
   with occlusion and depth agreement. Label unseen surfaces as synthesized;
   accept separately measured back/side views when supplied (or deliberately
   marked AI-generated alternate views for creative assets).
3. **Atlas/export/render**: inspect decoded attributes before bake, UV sampled
   atlas after bake, then embedded GLB channels. Base color RGB uses sRGB,
   roughness G and metallic B linear data with factors/vertex colors checked;
   compare unlit and multi-light renders, seam samples over welded geometric
   shared edges at near-inner UV positions, mipmap/gutter contamination,
   material boundaries and stable mesh binding across export. Avoid global
   brightening, exposure changes, or rewriting roughness/metallicity as colors.

Reference: [glTF 2.0](https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html),
[Intrinsic Image Diffusion](https://arxiv.org/abs/2312.12274),
[SUPRA method](https://github.com/Supra-3D/SUPRA-Tex/blob/9aa9b3589fd33dfb6ef34230321d4f33ddaa2ab7/docs/method.md).

## Concrete pinned-port gap

Current Comfy local chain3d uses WanGP 2f8de1aa48df28b53c6e7b0a775895307c83e584
via the native runner. The tracked SGLang WanGP recipe is also pinned to that
source. Actual upstream source inspected locally, clean Git blob identities:

- models/supratex/observation.py: 314d491f47588dbc06e47766acb3ae46380aafb3.
  The native GPU DDA has first-hit depth, alpha erosion, local mesh depth edge
  rejection and unique visible owner cells. It does **not** compare the source
  image's predicted depth. Material grid sampling can blend a contaminated
  source neighbor at a voxel center between source pixels.
- models/supratex/supratex_main.py: 2c39d889744cafe211a2808b3cfa2389bc2d8ae7.
  _observe first builds visible voxel row mask then texture_input uses
  bilinear sampling. _texture decodes then bakes PBR and writes a mesh. There
  is no upstream 19-phase render-gated atlas refinement in this path.
- models/supratex/pixal3d.py: 06f54356c58ed9e46827969956f4bc6e762e5436.
  camera_angle_from_moge only returns FOV from the geometry result.
- models/recon3d/moge2.py: cdc289ece8356084fe4867b8eb8e2e7dfe04ecfe.
  point_map already supplies points, camera-z, normal, validity and intrinsics.
  However on the VecShape -> Direct -> SUPRA path, _load_texturing does not
  instantiate MoGe. This path would need an explicit separate depth forward
  or externally prepared observations; do not assume the weight being in a
  lock implies it is loaded or that computing depth is free.

The upstream SUPRA release ([existing mesh texturing](https://github.com/Supra-3D/SUPRA-Tex/blob/9aa9b3589fd33dfb6ef34230321d4f33ddaa2ab7/docs/texturing.md))
uses source-vs-geometry depth filtering prior to material encoding and rejects
unsafe bilinear footprints, then independent optional --refine restores visible
albedo detail and gutters after export. Its dual-view recipe accepts a paired
back observation and prioritizes front at overlaps. It presently does not combine
depth pre-filter with dual-view mode directly.

## CPU reference implementation

supra_observation_contract.py is independent of GPU/vendor runtimes. It
establishes the conservative admission contract, inspired by the released
[image_depth.py](https://github.com/Supra-3D/SUPRA-Tex/blob/9aa9b3589fd33dfb6ef34230321d4f33ddaa2ab7/supratex/inference/image_depth.py),
[native_observation.py](https://github.com/Supra-3D/SUPRA-Tex/blob/9aa9b3589fd33dfb6ef34230321d4f33ddaa2ab7/supratex/inference/native_observation.py)
and [pipeline.py](https://github.com/Supra-3D/SUPRA-Tex/blob/9aa9b3589fd33dfb6ef34230321d4f33ddaa2ab7/supratex/inference/pipeline.py).
It is deliberately stricter than upstream optional fallback: the opted-in test
lane refuses an inadequate/degenerate fit instead of silently marking all
source pixels safe.

- Positive affine alignment of source camera-z to canonical mesh camera-z;
  three robust fits, sufficient overlap, nondegenerate ranges and median
  residual <= .02 canonical length; paired valid-positive depths only.
- Local depth residual high-pass in a 41px neighborhood near the union of
  source **and mesh** depth discontinuities (> .02 canonical length; 16px
  radius at 1024). A source-edge-only rule misses geometry-only occlusion.
  Even the union plus high-pass can miss the middle of broad or smooth
  disagreements; the strict opt-in default also rejects absolute calibrated
  residual > .02 canonical length outside edges, and refuses inadequate valid
  retained coverage. The optional edge-only diagnostic reproduces this blind
  spot and must not be used as a guarantee. Actual monocular depth uncertainty
  and shape disagreement can reject genuine surfaces; conservative refusal is
  preferred to falsely calling these measured material observations. These
  values are prototype policy, not universally optimal or equivalent to the
  upstream source-edge-only filter.
- Intersect existing per-ray valid geometry/alpha checks with source agreement
  BEFORE deduplicating owner IDs. On the retained voxel centers, use exact
  bilinear weighted sampling-support rules; outside/NaN UV is forbidden,
  and the total weight of unsafe source pixels must be <= 1e-6 (floating
  rounding tolerance, **not** a mathematical zero-contribution guarantee).
  Missing source/pair depth is not evidence.
- This CPU oracle's NumPy float64 math is not the GPU production sampler.
  Production should use the same actual Torch grid, normalization, dtype,
  align_corners=False, border padding and weighted unsafe mask, not a rounded
  second projection. Do not replace native DDA with this CPU prototype.

CPU tests on PC2, Windows offline NumPy 2.6.0/SciPy 1.18.1 (12 pass, Torch
test skipped), then existing WSL PyTorch CPU environment (13/13 pass, including
10,000 random UV exactly matching Torch unsafe mask threshold 1e-6). The
adversarial shape-only 20px-wide occluder with smooth source was missed by
the first implementation; the strict follow-up rejects all 2,560 mismatching
pixels with zero erroneous rejections in that synthetic case. The optional
edge-only comparator still misses some of that band. A smooth, edge-free
Gaussian depth displacement is now rejected in its discrepant center too.
A dedicated test distinguishes 0.5e-6 retained vs 2e-6 rejected unsafe
weight; tolerance=0 rejects both. Full
1024² synthetic camera-z fixture with an 8px shifted internal depth edge:
8,192/8,192 mismatched source pixels rejected; 1,040,384/1,040,384 matching
source pixels retained. Fit scale .35, offset .25; wall 3.47s CPU for the
standalone gate in Windows. Not an actual model speed/quality result and
does not include first-hit ray tracing, material inference, or any transfer.

## Integration and test gate (proposed, not enabled)

Keep the native GPU completion, scheduler, resident models, Sprint3D, original
precision and 4K settings. Do not replace geometry or discard the baseline.

1. Add a versioned immutable front-view observation artifact, hash-bound to
   source RGBA crop, camera and geometry: foreground, aligned source depth
   (NaN for invalid), albedo and MRA with declared color space, optional
   source provenance/known lighting. Distinguish external user-supplied depth
   from model estimates. A depth map for another image/camera must be rejected.
2. Extend native DDA to expose full-grid first-hit depth and per-ray owner
   records prior to unique reduction; same placement and 1024-pixel grid.
   Existing GPU occupancy remains. For actual alpha-trusted source regions,
   compute source/mesh depth agreement; validate overlap and fit with a receipt.
   Use exactly the same UV grid as texture_input to sample unsafe-mask support
   on GPU. No newly admitted voxel; store masks/stats and guarded-vs-unguarded
   latent inputs to permit CPU replay. A source-depth failure blocks this
   quality lane, not legacy defaults or all original assets.
3. In one controlled same-device run, reuse the exact fixed mesh and condition,
   capture material estimates *before* encoder and base-color attributes
   *before* bake, compare original and depth-gated observation sets with the
   same noise/sampling. If both map+shape valid, try upstream's official atlas
   refinement separately (only established 4096 PNG support), with actual
   de-lit albedo not generic RGB. It may be slower and the upstream exporter
   changes topology/UV; fixed geometry is required to claim material-only
   correction. If using own fixed-UV exporter, revalidate actual seam and mip
   behavior rather than claiming upstream gates by transplant.
4. Quality acceptance: establish controlled synthetic known-albedo materials
   (dark and light paint, bright plastic, gold/metal, thin occluders plus text)
   and known cameras/depth/other views. Evaluate unlit source-matched
   geometry and PBR response under two independently known lights; RGB MAE,
   perceptual color error on same semantic/visible surfaces; error on known
   albedo vs source RGB separately; silhouette and depth correspondence; observed
   coverage before/after; seam P95 RGB gap at corresponding welded surface
   samples; no geometry/MRA change in post-bake albedo-only stage. Reject
   all-green claims on single angle or on histogram only. Report actual GPU
   time, allocated/resident RAM/VRAM with fixed config and baseline. A broad
   color shift is not solved by making the image brighter.
5. For hidden surfaces use real additional views where possible or explicitly
   record generated view/unknown. Require geometric correspondence, avoid
   incompatible overlapping reference predictions and independently test
   held-out side/back. Separate scene/proxy nav and collision validation.

## Alternatives and licenses

SUPRA completion and original code MIT; the Qwen material adapter is research
noncommercial ([license](https://github.com/Supra-3D/SUPRA-Tex#license)).
Existing model.vecshape.candidate.json explicitly has research_only=true
and locks Qwen research license. Full SUPRA is not MIT-only. MoGe weights are
CC BY-NC-SA 4.0 per [official MoGe repository](https://github.com/microsoft/MoGe#license).
For commercial goals, lawful external calibrated observation inputs and
material estimates can bypass Qwen/MoGe (subject to remaining exact
dependencies and weight licenses). Other candidate material map frontend:
[Marigold IID Appearance v1.1](https://huggingface.co/prs-eth/marigold-iid-appearance-v1-1),
sRGB albedo, roughness and metallicity, trained on indoor scenes, effective
resolution roughly 768, OpenRAIL++-M conditions. It is not MIT, nor has
it been validated here. Other independent comparator: [Hunyuan3D Paint 2.1](https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1/blob/main/hy3dpaint/README.md),
mesh plus image, 6 views 512/768, vendor recommends at least 21GB for six
512px views; community license geography/usage and dependencies need review.
[TRELLIS.2](https://github.com/microsoft/TRELLIS.2) model+code MIT, with separate
dependency terms; shape-conditioned texturing is supported but pixel-faithful
original material is not guaranteed.

Official SUPRA fast 7-8s / 18.55s at 512/1024 are *three warmed A100 80GB*
service profiles with 4/12/12 steps and no refinement
([service](https://github.com/Supra-3D/SUPRA-Tex/blob/9aa9b3589fd33dfb6ef34230321d4f33ddaa2ab7/docs/service.md)),
not our single PRO6000 4K 25-step runs. Vendor optional refinement adds
around two minutes on RTX3090; existing PC2 market 117s warm workflow (different
reference) cannot rank the tested robot models, and the visual comparator has
no real albedo ground truth.
