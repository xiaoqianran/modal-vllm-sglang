# Ming Image 003: acceptance and permanent regressions (2026-12-29)

Both checkpoints used one RTX PRO 6000 Blackwell Server Edition, BF16,
12 diffusion steps, no GPU Snapshot, hash-verified Volume V2 weights and
self-built wheel images. These are distinct models/tasks, not a matched engine A/B.

| Metric | Design (vLLM-Omni 0.34.0, CUDA 13.0) | Design-Layer (SGLang 1.0.1, CUDA 13.4) |
| --- | ---: | ---: |
| Verified download incl. configs | 52.881 GB / 31 files / 45.43 s | 65.191 GB / 36 files / 47.426 s |
| Workload | 2048x2048, T2I, CFG 1 | 512x512, 2 RGBA layers, CFG 2 |
| Engine initialization | 214.413 s | 69.236 s |
| First native inference | 16.15 s | 23.289 s |
| Repeated native inference | 11.44 s | 4.796 s |
| Repeated SDK RPC | 15.046 s | 5.515 s |
| Sampled peak VRAM, 2 s sampling | 89,354 MiB | 52,158 MiB |

Identical input/seed within the same container was used for each pair.
Both Design images and both pairs of ordered RGBA layers decoded and passed
SHA256 readback; repeats were byte-identical. For the Layer fixture the composite
mean absolute RGB error compared with the input was about 2.27/255. This is a
single synthetic fixture, not a general quality benchmark. Layer repeated timing
benefits from repeated conditioning and should not be equated with varied-input
throughput. Neither measured peak fits a full-resident 48GB L40S configuration.
Both short-lived acceptance Apps stopped and owned GPU container lists were empty.

## Permanent regression cases

1. CUDA 13.4: Modal's build-time uv did not recognize the cu134 backend alias.
   Use the official explicit PyTorch index only for the hash-locked cu134
   path; preserve exact versions, wheel-only policy and required hashes.
   An offline test asserts the actual image-builder options.
2. FlashInfer: the official discovery shim is a metapackage that declares
   unrelated architecture providers. Install only the exact hashed shim with
   no dependencies, separately from the pinned SM120f provider and cubin
   wheel lock. Build assertions verify the actual discovered provider;
   tests reject reintroducing the meta dependency into either model lock.
3. Modal SDK metadata is absent in actual workers injected by Modal.
   Computing the dependency recipe on the GPU worker caused
   PackageNotFoundError before engine initialization. Resolve the recipe on
   the client and pass it through the image environment. Invalid/missing
   identity disables persistent caching. Offline regression injects the
   metadata failure and verifies remote startup and the no-identity fallback.
   The fixed environment was additionally verified in a real CPU Modal
   worker; only the env layer was built (7.14 s), not the dependencies.
4. A failed Modal enter hook may create additional worker attempts even when
   function retries are zero. Catch startup errors, clean up the subprocess,
   and report the failure via the actual method; an injected startup
   failure regression verifies the worker remains in a failed state rather
   than raising from enter. The first Layer failure was stopped after 46 s;
   the separately authorized corrected retest passed.

Run local regression before any cloud GPU allocation:

```bash
uv run python -m pytest -q tests/test_ming_pro6000.py tests/test_ming_layer.py tests/test_image_build_policy.py tests/test_versioned_images.py
```

CPU image construction and one bounded real device smoke test are separate
acceptance stages; passing offline fixtures alone does not establish GPU support.
For subsequent cold-start cache benefits, measure fresh containers independently;
no cross-container speedup is asserted here.
