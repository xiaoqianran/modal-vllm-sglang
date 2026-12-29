# SUPRA-Tex 4K: quality-preserving optional speedups

## Source review and scope

Reviewed WanGP commit `2f8de1aa48df28b53c6e7b0a775895307c83e584` and SUPRA-Tex optimization commit `9aa9b3589fd33dfb6ef34230321d4f33ddaa2ab7`. The original 25-step BF16 material completion, geometry/refinement, 4M-face target, 4096 PBR, native camera and export contracts are unchanged. This is separate from the existing Sprint3D GPU Atlas option.

| Optimization | Decision |
|---|---|
| [Fixed condition cache](https://github.com/Supra-3D/SUPRA-Tex/blob/9aa9b3589fd33dfb6ef34230321d4f33ddaa2ab7/supratex/optimizations/condition_cache.py) | Adapt the **idea** to the actual native completion call. It receives stable image observations; the native block repeats K/V projection of the same observation at every step. Cache only its original output. |
| [Shared conditioning](https://github.com/Supra-3D/SUPRA-Tex/blob/9aa9b3589fd33dfb6ef34230321d4f33ddaa2ab7/supratex/optimizations/sprint_conditioning.py) | The original optimization shares verified Pixal3D encoder weights across shape stages. VecShape DINOv2, Direct3D DINOv3 and SUPRA Qwen material encoders are not interchangeable. WanGP already caches reference material maps at normalized RGBA content identity. Do not force sharing. |
| [CUDA Graph](https://github.com/Supra-3D/SUPRA-Tex/blob/9aa9b3589fd33dfb6ef34230321d4f33ddaa2ab7/supratex/optimizations/adapters.py) | The reviewed implementation graphs the Pixal3D sparse-structure flow only when offload is disabled; sparse sizes, allocation pointers, MMGP hooks and tuning make a blind transplant unsafe. WanGP currently uses eager completion. No graph speed claim. |
| [Lean GLB](https://github.com/Supra-3D/SUPRA-Tex/blob/9aa9b3589fd33dfb6ef34230321d4f33ddaa2ab7/supratex/optimizations/sprint_glb.py) | WanGP already has its own direct binary glTF writer, preserving object camera/metadata/coordinate conventions, and lossless PNG compression level 3. Do not replace it with the Sprint trimesh exporter or change export frame. Parallel native PNG may be a later independent profiled candidate. |
| GPU bake/fill & students | Changes UV/fill/material or sampling behavior; not enabled. The official fast configuration uses fewer steps and much lower face limits. |
| Prefetch/parallel models | The Qwen reference material estimator does not depend upon final mesh. CPU preparation could overlap geometry; simultaneous GPU execution or residency requires explicit allocator/lifecycle coordination and measured headroom. It is not automatically faster on one device. |

## Static observation K/V

In [completion.py](https://github.com/deepbeepmeep/WanGP/blob/2f8de1aa48df28b53c6e7b0a775895307c83e584/models/supratex/completion.py), `CompletionTransformer.prepare` constructs the immutable observation tensors `o`, `mod_o`, `rope_o` once. Each of 60 blocks recomputes `observation_kv` every Euler step, independent of the changing noisy material and timestep. Native [attention_kit.with_prefix](https://github.com/deepbeepmeep/WanGP/blob/2f8de1aa48df28b53c6e7b0a775895307c83e584/shared/attention_kit.py#L2170-L2179) only slices and concatenates this ordinary tuple; the prefix is read-only in this call (not the dynamic/rolling-window branch). The adapter does **not** reuse the noisy material K/V or change attention kernels.

`supra_speedups.static_observation_kv` is an explicit context around one native WanGP job. It checks the exact completion and attention source hashes. It creates a fresh cache inside each native `completion.sample` invocation, only in inference/no-grad mode. Identity, versions (when available), data/storage pointers, shapes/strides, dtype, device, execution/autocast and parameter/buffer identity/versions are checked. Prepared inference tensors have no version counters; their read-only nature is proven only for this reviewed source and input identity is checked. Versionless weights are not cached. Weight swaps/unknowns or mutated outputs disable caching for that block. Changed prepared input or low VRAM clears the scope. Native results are returned unchanged for misses/bypasses. Cache references are released on success, abort and exception.

The admission ceiling is `min(8 GiB, 25% of measured free VRAM, free VRAM - 16 GiB)`, nonnegative. Storage bytes are conservatively counted; low-headroom rechecks happen periodically and on admission. System RAM expansion does not substitute for VRAM. For 1536 channels, one BF16 K/V pair costs approximately `6144 * observed_tokens` bytes per block. Caching 60 blocks with 10,000/20,000 observed cells costs about 3.4/6.9 GiB; larger inputs may intentionally cache only a subset. The 25-step sampler can call 60 static projections 1500 times; **at most** 1440 calls may be avoided when all 60 prefix pairs fit and native block storage remains stable. This is a call-count bound, not a measured speedup.

## Minimal integration

The module is deliberately independent so the current VecShape baseline is unaffected. A future acceptance option (e.g. `--supra-static-kv`, default false) should copy `supra_speedups.py` to `/opt/supra_speedups.py` with the already packaged runner files. CPU preflight can call the source guard using the local pinned source path (no GPU allocation). In the GPU runner after WanGP init and before submitting the job:

```python
from contextlib import nullcontext
from models.supratex import completion
from supra_speedups import static_observation_kv

context = static_observation_kv(completion, receipt) if use_static_kv else nullcontext()
with context:
    job = session.submit_task(params)
    # consume progress as usual, wait for job.result() inside this context
```

If the runner calls `completion.sample` directly, the same context can surround that call instead. Do not cache across jobs or change the proposed benchmark baseline. The receipt at `supra_static_kv` includes per-sample hits, misses, invalidations, bypasses, admission skips, free/peak/budget bytes, hit rate and host timing counters. Host timing is not synchronized CUDA kernel duration. End-to-end timing must come from the existing synchronized stage instrumentation.

## Verification

Offline contract tests cover exact toy numerical trajectory, per-run reset, bounded admission, device/dtype/weight/activation version invalidation, inference-versionless inputs versus weights, simulated VRAM pressure and exception cleanup. A CPU BF16 PyTorch fixture checks bit-equal 25-step trajectories using the same projection output, not an actual SUPRA GPU inference. Actual GPU effectiveness, peak memory, and 4K material quality remain unverified.

For a bounded next A/B: same reference/seed/weights/face target/Atlas, 25 steps and 4096 PBR, run eager then static-K/V option on the same hardware. Compare completion/total timings, static misses/hit rates, GPU peak, GLB geometry/index/camera and both decoded 4K images. Check whether bit equality holds; if GPU sampling is nondeterministic, report measured image differences rather than implying exact model output. If cache doesn't hit due to MMGP weight offload or produces no measurable benefit, retain the eager default. No extra GPU run was conducted during this source and CPU review.
