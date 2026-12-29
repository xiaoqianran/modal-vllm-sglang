# Modal image build policy

Both recipes produce Modal Images. Prefer compatible prebuilt components and reusable
layers, not one base for the entire repository. CPU and ordinary Python workloads often
fit Debian Slim + pinned wheels. Complex CUDA engines can instead use a pinned official
linux/amd64 image. Choose on measured cold start, billed GPU time and maintenance.
Keep weights outside the image and changing application code last. Deploying, compiling
and initializing an engine are different events. Retain a working default until the
alternative passes correctness and reproducible workload tests.

## Repository inventory and decision (2026-12-27)

The user's preferred direction is **self-configured, pinned dependencies
using upstream precompiled wheels/binaries** wherever the required
capability and CUDA compatibility are verified. This means owning our
installation recipe, not compiling every GPU kernel or maintaining our
own upstream CUDA/engine fork. Use official engine OCI images as a
reference and fallback when their proven environment is safer or easier
to maintain. Record any performance/cost exception based on real tests.
The preference does not supersede the measured results below, nor
authorize a wholesale migration of working production deployments.

Inventory at Git source `51fd9b26306c9eeb1a3ab94099888b184c8191dc` (source directory labels translated to the current family numbering; original recipe count unchanged):

| Current recipe category | Model-directory IDs | Count |
| --- | --- | ---: |
| Project-configured dependencies, including direct CUDA OS bases | 001, 002, 005 (SGLang + vLLM), 008, 009, 013, 020, 010 (Singularity SGLang), 023, 026, 027, 024 (vLLM), 025 (vLLM) | 14 |
| Thin upstream Tela native binary/package integration | 010 (Tela), 011 (7B + 3B), 016, 017, 019 | 6 |
| Heavy upstream engine OCI / external engine environment | 007, 012, 024 (SGLang), 025 (Auto + Resident) | 5 |
| Total |  | 25 |

This counts repository directories by their current default or candidate
recipe, not deployed services, independent model families, or completed
GPU acceptance. A Debian/uv or thin native setup still produces a Modal
Image. Recipe 013 starts from an NVIDIA CUDA base and configures its
dependencies; it is not a full upstream inference server OCI. Recipe 010 Singularity SGLang (formerly 021)
is a candidate, not evidence of production readiness. Recipe 007's
current app delegates to the separate Qwen3.8 SGLang backend checkout;
its archived `model.json` describes the older vLLM OCI configuration,
not the live app's engine. The five heavy OCI entries are not an
instruction to switch them today.

### GPU family and image reuse boundaries

A reusable full engine image should serve all compatible model services
that need the same OS/Python minor, engine and CUDA/Torch versions,
native dependencies, precision/kernel requirements and GPU target
coverage. Keep weights, generated artifacts, model config and changing
application code outside the dependency image where possible.
Build and validate a compatible engine image once, retain an immutable
Modal Image ID in the intended account/workspace, and optionally give it
a versioned private name for discovery. Reuse that ID rather than importing
the same OCI or reinstalling the same entire dependency graph. Do not
combine unrelated engines into one oversized image simply to share a tag.

| Target family | Typical hardware (verify actual device) | Kernel cache target |
| --- | --- | --- |
| Ada | L40S | SM89 / compute capability 8.9 |
| Datacenter Blackwell | B200 | SM100 / 10.0 |
| Datacenter Blackwell Ultra | B300 | SM103 / 10.3 |
| Workstation/server Blackwell | RTX PRO 6000 Blackwell | SM120 / 12.0 |

Modal `B200+` can allocate either B200 or B300; enable it only when both
SM100 and SM103 paths are validated (the provider documents a CUDA 13.1+
requirement for B300). GPU labels, especially capacity/fallback labels,
are not reliable architecture detection. Resolve the actual runtime GPU name, driver,
`torch.cuda.get_device_capability()` and compiled CUDA version in the
container before choosing architecture-specific kernels; compare against
the supported architectures of upstream wheel/cubin and any explicit
feature-specific target such as `sm_100a`. A CPU build probe is not a
GPU ABI/driver or real inference test. Other architectures (such as
SM75 T4 and SM90 Hopper) need their own compatibility check, not a
Blackwell-only cache by default. See NVIDIA's
[compute capability table](https://developer.nvidia.com/cuda/gpus),
[cubin/PTX compatibility explanation](https://developer.nvidia.com/blog/understanding-ptx-the-assembly-language-of-cuda-gpu-computing/),
and [Modal GPU selection](https://modal.com/docs/guide/gpu).

Keep architecture-specific compile caches isolated by actual GPU
capability, driver/CUDA/toolchain and engine/software fingerprint, with
separate workload/model configuration identity where generated kernels
depend on it. Only reuse a different GPU family's precompiled artifact
when upstream compatibility and actual tests establish it. Preserve
model-cache namespaces by resolved model revision/fingerprint; do not
merge writable caches just because service names or GPUs look similar.
A named image does not imply a compiler cache hit, a loaded model in
VRAM or a valid GPU snapshot. Use explicit priming/restore evidence and
new real workload tests before moving a candidate to a production default.

| Service | Base image | Installation |
| --- | --- | --- |
| MOSS | Modal Debian Slim, Python 3.12 | Omni 0.34.0 / vLLM 0.34.0, CUDA backend cu130; prefetch vLLM kernels |
| Pika | Modal Debian Slim, Python 3.12 | Verified official SGLang nightly wheel, CUDA wheel links, FFmpeg |
| MiniMax H3 Image | Modal Debian Slim, Python 3.12 | Same verified SGLang nightly wheel and CUDA wheel links |
| Qwen3.8 Pi | External SGLang backend; archived vLLM spec unchanged | Native wheel import/CLI audit passed; model store unavailable for GPU test |

MOSS native configuration follows the upstream [vLLM-Omni 0.34.0 release](https://github.com/vllm-project/vllm-omni/releases/tag/v0.34.0).
The original registry baseline is
`vllm/vllm-omni@sha256:f713b909f16cf8c7901f17c3aee3f471cbee5fbde5603b7dbe2631630887d7c2`.
A source change does not alter existing deployed apps.

MOSS and MiniMax Omni pin the upstream-compatible Omni/vLLM 0.34.0 pair on cu130. The cu132 nightly candidate was rejected after a real image-build import failure. The 0.32.0 measurements below remain historical. MiniMax Omni is a separate candidate service using 0.34.0, a local encoder view, and layer offload; GPU acceptance is pending.

## Native image configuration

```json
{
  "image": "debian_slim",
  "python_version": "3.12",
  "uv_packages": ["vllm-omni==0.34.0", "vllm==0.34.0"],
  "uv_torch_backend": "cu130",
  "build_commands": ["flashinfer install-cubin-wheel", "flashinfer install-jit-cache-wheel --cuda-version 13.0 --mode minimal --sm sm120"]
}
```

The base image and explicit Python minor version are separate from the model
weights. The shared builder uses Modal's native uv installer, without adding
a separate uv dependency. `uv_torch_backend` is optional; when provided it
selects an explicit CUDA backend and requires `uv_packages`.
`build_commands` run after package installation and are for additional
model-specific system dependencies and compatibility actions. MOSS prefetches FlashInfer cubins and only the JIT cache provider for its configured RTX PRO 6000 (SM120) on the CPU builder. Direct FlashInfer CLI commands avoid vLLM CLI device detection. When changing GPU architectures, review the SM target.
Sources are mounted last with `copy=False`.

Registry configurations continue to use `Image.from_registry` and may
specify `uv_packages`. Registry Python versions are determined by the base.
Existing SGLang source-wheel builds retain their Rust extension build flag.

Native installation avoids importing a large external engine image, but
CUDA/PyTorch wheels, kernel prefetch, dependency resolution, image saving
and Modal caching still affect the build. Modal's installer may itself import
a small uv utility image; eliminating the engine import is not a guarantee
that no OCI-related log lines will ever appear.
Keep model weights in the existing Volume; changing an image does not
require downloading the weights again.

## Locked engine dependencies (Linux / CUDA)

MOSS and MiniMax Omni reference `runtime/serving/locks/vllm-omni-0.34.0-cu130.txt` through `uv_requirements`. The model specifications retain their top-level engine pins. The shared builder rejects locked Omni/vLLM/CUDA combinations not listed in OMNI_COMPATIBILITY. A new compatible pair and official binary wheels must be available from upstream before changing that policy. All four media services currently use cu130. Prefer upstream-built wheels over a newer CUDA minor version; do not maintain a separate engine/kernel compilation pipeline. The failed cu132 experiment remains in commit 81e1fbd for historical diagnosis. Do not retag binaries or bypass dependency checks. The shared builder uses the Modal SDK default (official `ghcr.io/astral-sh/uv:latest` on new builds), rejects missing or stale locks and installs with `uv_pip_install(requirements=...)`, `--require-hashes`, the official PyPI index and explicit CUDA backend. Lock changes affect the deployment fingerprint of models that reference the lock. Existing cached images are reused; switching the `latest` tag upstream does not guarantee a rebuild of a cached layer. Engine versions and wheel hashes remain locked even when uv itself is updated.

`uv_only_binary` accepts `true` (all packages) or a list of critical binary packages. Omni restricts vLLM, vLLM-Omni, PyTorch, FlashInfer and Triton to wheels. The existing pure-Python openai-whisper source distribution is permitted. Pika and MiniMax SGLang reference the shared `sglang-20261124-cu130.txt` lock and retain the binary-only policy.

To refresh the Omni lock, use the release-pinned input `runtime/serving/locks/vllm-omni-0.34.0-cu130.in`. Resolve for the remote platform, not Windows:

```bash
uv pip compile --no-config --python-version 3.12 \
  --python-platform x86_64-manylinux_2_39 --torch-backend cu130 \
  --index-url https://pypi.org/simple \
  --only-binary vllm,vllm-omni,torch,flashinfer-python,triton \
  --generate-hashes --no-header --no-annotate runtime/serving/locks/vllm-omni-0.34.0-cu130.in \
  -o runtime/serving/locks/vllm-omni-0.34.0-cu130.txt
```

To refresh the SGLang lock, use the existing official direct Wheel requirement from the model's uv_packages as the input, add --extra-index-url https://docs.sglang.ai/whl/cu130/, replace the binary package list with --only-binary=:all:, and output sglang-20261124-cu130.txt. Keep the direct Wheel URL and its SHA-256 fragment intact.

On engine upgrades, use a new lock filename and update both model configurations. CUDA setup commands occupy separate layers so model-specific system dependencies do not invalidate shared prerequisites. Runtime source remains mounted last. The locked recipe requires real image-build and GPU acceptance before production rollout. Hashes authenticate dependency distributions, not isolated source-build outputs or every runtime-generated kernel.

## Reproducible environment benchmark

The first workload is 025 FLUX.3 Klein vLLM (legacy selector 033), vLLM-Omni/vLLM 0.34.0, BF16, L40S,
1024x1024, 16 steps, seed 42, one prompt, one GPU/container. Keep region, profile,
environment, model-ready fingerprint and repository revision fixed. A uses the pinned
official linux/amd64 OCI, B the existing locked Slim + uv recipe, C the same B recipe
plus persistent compiler caches. Compare entire environments, not uv in isolation.
D plans a separately approved snapshot of the measured A/B/C winner.

```bash
python -m tools.compare_environments 025 --experiment flux-env --arm A
python -m tools.compare_environments 025 --experiment flux-env --arm D --snapshot-base B
python -m tools.environment_evidence A/report.json B/report.json C/report.json
```

Plans do not contact Modal. For one **approved paid A/B/C trial**, select the matching
`MODAL_PROFILE` and `MODAL_ENVIRONMENT`, then append `--execute --profile NAME
--environment NAME --output NEW_DIRECTORY`. For C, first run a unique empty-cache
namespace. A separate invocation with `--prime-from FIRST/report.json` reuses those
files in a fresh container after checking hardware, software and cache identities. Files
on disk do not prove that every kernel hit. Do not share a writable primer concurrently.
The runner does not download weights, force rebuild, overwrite evidence or retry an arm.
It deploys the same unique SDK-only app twice, requests readiness, checks a first PNG
and three hot PNGs on that container, and stops the app. Limits: 20 min client wall
including build, up to 9 min GPU-phase waiting, plus 30 s cleanup; not a hard billing cap.
After interruption, check the unique App name/ID in report.json. A stop acknowledgment
does not prove no residual charges.

First-observed deployment may reuse existing layers. First/warm latency is SDK through
durable publication, excluding PNG download. Readiness RPC, engine initialization and
runtime setup hook are separate. Missing platform startup, weight/JIT spans or attributable
billed GPU seconds remain null. Never substitute wall time or engine time for a bill.
Review output integrity, transitive dependencies, native fallbacks and the locks/digests/
patches each recipe needs before selecting it.

[D: GPU snapshots](https://modal.com/docs/guide/memory-snapshots) require a deployed
app, actual capture and distinct restore, matching weight identity and a valid fresh
output. They can increase host RAM demand and fail for a particular runtime. D execution
is intentionally blocked in this pilot. [Images](https://modal.com/docs/guide/images),
[registry images](https://modal.com/docs/guide/existing-images), [billing](https://modal.com/docs/guide/billing).

## Measured FLUX environment A/B (2026-12-27)

One approved L40S container per arm, Modal `zhangchenzer/main`, region
`us-east`, 4 CPUs, 65536 MiB memory, BF16, 1024x1024, 16 steps, seed 42.
Both produced the same original red-cup prompt, one first and three warm
generations in the same container. A used the pinned upstream OCI digest
`29d77930a3664fd626c3def37ed2f296be71a1d2b8676ac5421e2f78a3f4805a`;
B used the existing Slim + locked uv recipe. Both ran from commit
`ea74d4f2dd567d866b0865bb73b9ac976e92ed6e` with FLUX revision
`3b767ff9b5261d71645e2ec49d87d298d955238d` and model-ready fingerprint
`b86986ecfc3f5800d7ecde65b05f021050ae6a590bcbe789b20d351af9a315ef`.

| Measured seconds (unless stated) | A: official OCI | B: Slim + uv |
| --- | ---: | ---: |
| First observed deploy | 300.586 | 330.528 |
| Identical repeat deploy | 3.354 | 4.411 |
| Readiness RPC including scheduling | 159.702 | 162.060 |
| Engine initialization | 147.315 | 156.299 |
| Runtime setup hook | 2.911 | 0.263 |
| First inference SDK receipt | 11.665 | 11.694 |
| Warm SDK receipts (3) | 4.936 / 5.146 / 5.133 | 5.097 / 4.717 / 5.098 |
| Warm median | 5.133 | 5.097 |
| Sampled peak VRAM (MiB) | 22138 | 22139 |

The OCI base build took 266.45 s (registry copy about 13 s, rootfs unpack
156 s, filesystem copy 26.65 s, save 58.98 s). B's image logs recorded
base 9.24 s; 263-package uv layer 119.18 s (resolve 1.24, prepare 62,
install 8.65, bytecode 14.87, save 24.81 s); FlashInfer cubin layer 88.37 s;
cuDNN override 6.55 s and version check 9.85 s; engine/import validation
69.56 s; environment layer 4.79 s. Wall time includes other registration
overhead; first observed deploy may reuse existing layers. Engine startup
is not GPU allocation or billed time. Reported request time covers SDK
submission through durable result receipt, excluding image download.
B's engine log also recorded 10.67 s weight loading and 13.073 s total
model loading before regional compilation/warm-up. These log spans are not
matched A/B measurements. Comparable platform-startup/weight/JIT metrics
and attributable GPU billing were not captured; receipt fields remain null.

Both actual environments reported NVIDIA L40S, driver 620.70.10,
vLLM/Omni 0.34.0, Triton 3.8.0, Diffusers 0.42.0 and FlashInfer 0.7.3.
A reported Python 3.12.3 and torch 2.14.0; B Python 3.12.16 and torch
2.14.0+cu130. Complete package inventories differ (receipt SHA-256:
A `7151b32ab97b110c825d2b6597044f4a2c56e4df697f2ee84082e7e99032a806`,
B `c00bd369241523587332d84d16f0daed1eab2d50fd53e62da38ceacc4896fa3e`).
This measures whole environments, not the causal effect of uv alone.

Independent acceptance verified all eight RGB PNGs (1024x1024), exact
byte counts and SHA-256. Same-arm results were byte-identical:
A `b9c6ecdb3ceaa557f812f452614ce66b524bf0cf4ff14577a12603a30366c74a`,
B `7edf8ad4e773ebd2c3e5d275047329b0f846144c142d1c3f3a776a4580ec4b3c`.
Across arms, RGB MAE was 0.10992 on a 0-255 scale and PSNR 57.309 dB;
visual inspection found the cup, backdrop and shadow indistinguishable.
This single input does not establish quality equivalence for all prompts.

- A [app](https://modal.com/apps/zhangchenzer/main/ap-fmeBoIAKqyAQNGzeCe3Abp),
  GPU container `ta-01MAVKFQ6ZVAAD912YNSQVJ3QR`,
  readiness call `fc-01MAVKFQ1KQKG0EX2C25VKMCKB`.
- B [app](https://modal.com/apps/zhangchenzer/main/ap-oUOMlCqKY5ran2UISbnklM),
  GPU container `ta-01MAVM0S046TDJNX907SQPWJHR`,
  readiness call `fc-01MAVM0RQ5YVQ00WPN1RW0H5NK`.
- The CPU-only modal-benchmark 1.5.3 weight pull verified 20 files,
  20,320,939,707 bytes in 37.284 s before either GPU trial. All three owned
  CPU apps and both benchmark apps stopped with zero tasks; a separate
  container-list check returned empty at 19:29:45 UTC+08.
- Local original evidence: PC2 `D:/tmp/modal-envbench-1227-A/report.json`
  and `D:/tmp/modal-envbench-1227-B/report.json` with their PNGs. The
  summary CLI accepted both receipts without exclusions. No generated
  files are committed.

For this heavy engine, A saved about 30 s in first-observed deployment,
but repeat deployment and hot generation were close. A single container
per recipe cannot establish a stable speed ranking. Retain both methods
and leave production defaults unchanged. C (persistent compiler cache)
and D (snapshot) did not run. Future approved independent A/B trials
should run in parallel when GPU quota and budget permit: use independent
apps, output directories and cache-write namespaces, the same read-only
model cache, bounded concurrency, and separate cleanup. Avoid
parallelizing dependent priming/restore steps. Record concurrent
contention if it occurs; distinguish parallel throughput from standalone
latency.

## Optional named images and registry fast pull

An existing Modal image can be reused as an immutable base:

```json
{"image": "modal:im-oGxoguWosXh998AsKCvuGJ"}
```

This is an account-scoped image ID, not a portable registry reference.
The shared builder resolves it with `Image.from_id`; normal downstream
dependency, environment and local-source layers still apply. When replacing
the entire engine dependency recipe, remove only the install steps and
environment overrides that were already provided by that base. Do not
publish an image with private model weights, application secrets or user data.
A named tag can be overwritten by Modal's publish API; a deployment must
pin the immutable ID, not a mutable name or `:latest`. Keep the original
digest/lock recipe so the image can be reconstructed.

The tool below publishes **only** a new private tag for an already-built ID.
It performs no build or registry upload and defaults to an offline plan.
Use a unique versioned name; existing names are refused. The server does
not provide a compare-and-swap on publish, so never run two writers to the
same name concurrently. Verify the tag after publication.

```bash
python -m tools.publish_named_image im-oGxoguWosXh998AsKCvuGJ \
  --name envbench-flux-oci-20261227-29d77930:v1 \
  --profile zhangchenzer --environment main
# Use --execute only to publish a new name. Use --verify to read back a
# previously published tag and validate its ID.
```

Actual named-image verification, 2026-12-27: the official OCI base from
experiment A (`im-oGxoguWosXh998AsKCvuGJ`, verified in the original
266.45 s base-build log against the exact source digest) was privately
named `envbench-flux-oci-20261227-29d77930:v1` in zhangchenzer/main.
New-name preflight took 2.011 s, publication 1.827 s, exact tag/ID
readback 2.432 s. No base rebuild, image upload, model download or GPU
was requested. These control-plane times are not a cold-container
startup benchmark. All production specs retain their current image recipes.

A separate real CPU reuse check resolved the same existing ID directly in
0.320 s and through its named tag in 0.288 s; both returned the identical
base. It then built only a lightweight offline-environment layer in
17.79 s (no registry-source import) and invoked one network-blocked CPU
Python import smoke: ready RPC 26.007 s, torch/vLLM/Omni imports 20.625 s,
versions 2.14.0 / 0.34.0 / 0.34.0, no model load or GPU. The CPU logs
warned that vllm._C and CUDA runtime were unavailable; this is Python
import acceptance, not a new GPU or native-extension test. The prior
real GPU A test used this base. Resolve app
`ap-JHJiYIR7BCNLdD5ju5dCrK` and smoke app `ap-SLB1x9g11jGP5QhpdycFSa`
(call `fc-01MAVMTVPSMGCF478APXYXD0YB`) stopped with zero tasks, as did
one earlier metadata-only attempt interrupted by Windows console encoding
before any lookup or smoke. No containers remained. Receipt:
`D:/tmp/modal-named-1227-cpu-corrected/report.json`. To repeat the existing
image lookup and CPU acceptance, generate a plan with
`python -m tools.compare_registry_imports --existing-id ID --named NAME`;
execute only on an explicit approved account/environment. These lookups
avoid registry reimport, rather than accelerating a genuinely new image.

[eStargz fast pull](https://modal.com/docs/guide/fast-pull-from-registry)
requires OCI layers encoded at the source registry; naming an existing
gzip image does not convert it. For a matching-content candidate, use a
FROM-only Dockerfile and Buildx direct registry output with eStargz
compression. Verify registry permissions, redistribution rights, budget,
target digest and layer/content equivalence before a real comparison.

```bash
# Offline instructions only: does not push or contact Modal.
python -m tools.compare_registry_imports --repack-target docker.io/your-org/omni:estargz-v1
```

No converted FLUX-sized image has been published or tested. Do not
conflate a cached named-image lookup, registry image import, CPU import
readiness, GPU engine initialization, or billing. Reports must retain
actual eStargz activation evidence (the documented importer log marker);
otherwise label it unknown. Use the same source image, engine versions,
hardware/workload and cache conditions for causal speed comparisons.

## Matched public OCI compression import (2026-12-27)

The import-only mode can compare other verified public image digests
without requiring Omni or running application code:

```bash
python -m tools.compare_registry_imports --image docker.io/vllm/vllm-openai@sha256:c2e25b009b8319d13555ef770547208444d6d5d8ab6eed6ef407871863a32ec1 \
  --import-only --check-id-reuse
```

Two official vLLM 0.36.0 linux/amd64 manifests were tested in parallel
on zhangchenzer/main with Modal 1.7.1, one owned CPU image builder per
digest and a 600 s deadline each. Neither image was converted by us.
Registry metadata confirmed 41 layers per image and identical ordered
uncompressed rootfs diff IDs, build history, architecture and creation
timestamp. The config blobs differ only by an omitted null OnBuild.
The gzip manifest has ordinary gzip layers; the zstd manifest has
ordinary OCI zstd layers. Neither contains eStargz TOC annotations.

| Observed metric | gzip | zstd |
| --- | ---: | ---: |
| Compressed registry layer bytes | 10,151,030,484 | 8,011,060,633 |
| First observed SDK import (s) | 192.010 | 179.744 |
| Modal builder log total (s) | 184.60 | 172.61 |
| Blob copy to manifest (approx. s, logs) | 18 | 44 |
| Unpack rootfs (approx. s, logs) | 88 | 56 |
| Copy unpacked filesystem (s, logs) | 15.01 | 17.90 |
| Save image (s, logs) | 57.00 | 48.18 |
| Repeat registry SDK import (s) | 0.412 | 0.371 |
| Immutable ID resolution (s) | 0.297 | 0.299 |

- gzip manifest `c2e25b009b8319d13555ef770547208444d6d5d8ab6eed6ef407871863a32ec1`,
  [app](https://modal.com/apps/zhangchenzer/main/ap-60WnNbL6wugbOLkaXNY04L),
  Modal image `im-7Hhp2w0mdvW74e9CZf6EEC`, builder
  `ta-01MAVN8EXQWT942Z4H50NSC3QB`.
- zstd manifest `b0eeabd3a2937848d30e7c437c8bab07f370000501d4e700da3881b26818e2fd`,
  [app](https://modal.com/apps/zhangchenzer/main/ap-YWAsBeVwUWUVwQLxEutiss),
  Modal image `im-QP1rwrl7oBahuPlQXGgFSH`, builder
  `ta-01MAVN8DXTGE228VBQ0PG373RB`.
- Both logs show actual registry copying, rootfs extraction and saving;
  no eStargz activation marker was observed (receipt status unknown).
  Two fresh local Image handles returned the same immutable ID within
  each arm, followed by explicit ID lookup.
- Original reports and logs: PC2 `D:/tmp/modal-vllm-import-1227-gzip/report.json`,
  `D:/tmp/modal-vllm-import-1227-zstd/report.json` and sibling `.log` files.
  Both apps stopped with zero tasks (gzip 19:51:13, zstd 19:50:59 UTC+08);
  independent container list empty at 19:51:34. No inference, GPU,
  model downloads, upload or named-image publication was performed.

The zstd manifest is 21.08% smaller and this observed first import was
about 12.27 s faster (6.39% lower elapsed time). Metadata compression
size is not proof of actual transfer bytes: Modal may reuse layers
and both jobs ran concurrently on the same platform. The first cache
state is unknown; this is one matched-content observation, not a
repeatable cold-import benchmark or proven eStargz speedup. Cache hits
and immutable ID lookup were much faster than first-observed imports.
Do not change production recipes just for this result. Compare end-to-end
GPU startup separately under approval.

## Matched cross-registry vLLM 0.34 import (2026-12-27)

A second approved parallel CPU-only test compared the public HF registry's
uncompressed OCI artifact with the Docker Hub gzip artifact. Independent
anonymous registry requests verified both exact source manifest hashes
and the identical raw config SHA-256
`0372147e2b3daa1baa5c6aa9b90ae5de2f926e25742650f91fa24dbca9cc645a`.
Both are linux/amd64, 40 layers, created 2026-11-16T04:49:56.979422945Z.
The ordered rootfs diff ID list was identical (SHA-256 of
`json.dumps(rootfs["diff_ids"]).encode()`:
`669799eef5e799ce6bbef043501a245e2d62e90bb4ebd104f7ccd75544f2b848`).
HF used 40 ordinary uncompressed OCI tar layers; Docker 40 gzip layers.
Neither contained eStargz TOC annotations. HF public anonymous registry
authentication and the Docker tag `v0.34.0-x86_64` were verified before
the tests. This establishes equivalence of source content, not runtime
ABI or post-import configuration; the importer may normalize metadata.

| Observed metric | HF registry uncompressed tar | Docker Hub gzip |
| --- | ---: | ---: |
| Registry layer bytes | 25,934,919,168 | 10,036,518,499 |
| First observed SDK import (s) | 264.595 | 193.793 |
| Modal builder log total (s) | 256.86 | 184.96 |
| Blob copy to manifest (approx. s, logs) | 95 | 11 |
| Unpack rootfs (approx. s, logs) | 113 | 111 |
| Copy unpacked filesystem (s, logs) | 10.36 | 15.06 |
| Save image (s, logs) | 32.28 | 39.38 |
| Repeat registry SDK import (s) | 0.385 | 0.366 |
| Immutable ID resolution (s) | 0.282 | 0.289 |

- HF `cr.hf.co/vllm/vllm@sha256:ac674f4d2ace97cb1514df850c735642331ca3d40a8fcafeb58baaba2490e635`,
  [app](https://modal.com/apps/zhangchenzer/main/ap-fmD2FItO9sOcsJZp14XQYk),
  Modal image `im-sKLuHxQHZKNqJS6LlzyWA3`, builder
  `ta-01MAVNTAE3KS15QSZQC54650YB`.
- Docker `docker.io/vllm/vllm-openai@sha256:cf5b2fdd087eb4f6d261736967cc5cde974bd22ff4df50365f8fa419b6b4c484`,
  [app](https://modal.com/apps/zhangchenzer/main/ap-Polm3jKnKKMSCN5h8Qm61y),
  Modal image `im-AD7tTuYfaMRUovjCn6VC7d`, builder
  `ta-01MAVNTAC0J36SS2P7CSB8CHAB`.
- Actual import-only receipts both passed, fresh repeat handles resolving
  the same ID in each arm. Local evidence:
  `D:/tmp/modal-vllm-hf-1227-registry/report.json`,
  `D:/tmp/modal-vllm-hf-1227-docker/report.json` and sibling `.log` files.
  App stop times 20:02:10 (HF), 20:01:00 (Docker) UTC+08; independent
  exact app checks at 20:02:35 found both stopped/tasks0/own containers
  empty. Unrelated account containers were untouched. No retries, forced
  cache bypass, GPU, inference, model download, registry upload or named
  image publication.

HF raw OCI registry import worked with Modal's ordinary registry importer
without requiring an account-specific registry secret. The raw manifest was
2.58x larger; in this run HF was 70.80 s slower (+36.5% vs Docker) with
similar unpack durations, so the main observed difference was blob copy.
No native Xet partial transfer, direct Xet client or eStargz fast-pull
activation was demonstrated (marker count zero in both importer logs).
The test includes two different registries and compression formats,
simultaneous builds, unknown initial layer/cache state and one sample
per arm. Manifest byte counts are not measured network bytes. This cannot
isolate registry latency, compression or underlying storage effects.
Prefer verified reusable image IDs and keep existing production defaults.

## Representative CPU environment builds (2026-12-27)

Three deliberately different **capabilities**, not three equivalent full
engine distributions, were tested through the same image builder. The
tracked `benchmarks/representative_cpu_recipes.json` selects exact OCI
digests and/or explicit wheel pins; the SGLang wheel arm also uses its
existing SHA-256 requirements lock. Example offline plan:

```bash
python -m tools.compare_registry_imports --build-recipe torch271-wheel --import-only --check-id-reuse
```

Six arms in zhangchenzer/main, at most four concurrent, 900 s per recipe,
no GPU, model weights, server, registry upload or production redeployment.
Each base recipe uses the shared image builder without local runtime code
mounts. First and repeated SDK builds use fresh handles; immutable ID
verification is separate. The dependency audit adds a CPU build layer
checking package metadata, actual Python imports, Python minor/architecture,
Torch compiled CUDA, and the full installed package inventory hash/count.
An audit layer being built or cached alone is not proof of a fresh audit;
only the actual logged marker or previously attributable evidence verifies
it. First observed build cache state is unknown unless logs establish
which particular layers ran.

| Capability/recipe | First observed SDK build (s) | Repeat (s) | ID lookup (s) | Actual CPU package audit |
| --- | ---: | ---: | ---: | --- |
| vLLM 0.34 text, official OCI | 22.783 | 0.969 | 0.294 | Incomplete: python alias absent |
| vLLM 0.34 text, Slim + uv | 86.547 | 1.041 | 0.305 | PASS, 17.912 s corrective audit |
| SGLang 1.0.1 core, official OCI | Unknown | Unknown | Unknown | Source OCI build only, 408.56 s server log |
| SGLang 1.0.1 core, hash-locked Slim + uv | Failed before resolution | Unknown | Unknown | Not run: uv rejects cu134 |
| Torch 2.7.1 + Diffusers, official OCI + overlay | 112.037 | 1.472 | 0.291 | PASS, 10.409 s corrective audit |
| Torch 2.7.1 + Diffusers, Slim + uv | 35.023 | 0.877 | 0.279 | PASS, 14.242 s corrective audit |

**Heavy text engine:** vLLM OCI uses the exact earlier v0.34.0 source
digest `cf5b2fdd087eb4f6d261736967cc5cde974bd22ff4df50365f8fa419b6b4c484`;
its raw source was already imported (193.793 s SDK observation in the
previous cross-registry experiment), so 22.783 s here reflects reuse plus
entrypoint and env layers, not a second cold import. The two new small
layers took 10.63 and 8.50 s in server logs. The wheel dependency layer
built in 73.35 s: resolve 0.847, prepare 18.77, install 7.58, bytecode
14.95, save 23.08 s. Actual wheel CPU audit verified Python 3.12.16,
torch 2.14.0+cu130, torchvision 0.29.0+cu130, torchaudio 2.11.0+cu130,
vLLM 0.34.0, FlashInfer Python 0.7.3, compiled CUDA 13.0 and imported
torch/vLLM; inventory 202 packages. The audit against the cached official
image could not execute unqualified `python`; it was not an engine import
failure. The native text-only wheel recipe also is not a full vLLM-Omni
environment, nor does it include an explicit FlashInfer cubin/all-architecture
JIT cache preload. Native prebuilts may include extra component kernels,
system libraries or precompiled architectures, and the wheel environment
may compile kernels at GPU initialization. A Python import cannot compare
that GPU startup/ABI cost.

**Complex SGLang core:** official digest
`23692ebf12789ecc8e6378349fae61e87dbf23478900699e74b899ec4eb113cc`
(17,748,840,658 registry bytes, 71 gzip layers). The actual cloud builder
recorded copying blobs about 16 s, unpacking 267 s, copying rootfs
44.24 s, saving 63.31 s, and built source image
`im-MV3AesNJ8AaoYtFvLuK96Z` in 408.56 s at 20:30:30 UTC+08.
The PC2 client disconnected before entrypoint/env recipe completion,
repeat, ID resolution or CPU audit; do not label server base log as SDK
recipe success. The matching-core wheel attempt failed immediately
because pinned uv 0.12.5 does not accept `--torch-backend=cu134`; it
did not fail downloading model weights or running SGLang. Current
[upstream uv backend source](https://github.com/astral-sh/uv/blob/main/crates/uv-torch/src/backend.rs)
also does not list cu134. The official PyTorch
[cu134 wheel index](https://download.pytorch.org/whl/cu134/) independently
listed exact hash-matching torch 2.15.0, torchvision 0.29.2 and torchaudio
2.11.1 wheels for the existing lock; PyPI sglang-kernel 0.4.12 x86_64 hash
also matched. A future candidate can retain the exact hashed lock and
CUDA validation while using an explicit trusted upstream HTTPS index or
direct hash-pinned wheels instead of the unsupported backend selector
([uv PyTorch guide](https://docs.astral.sh/uv/guides/integration/pytorch/)).
This alternative was not installed/tested here, and no CUDA downgrade
or production configuration change was made. Core-only lock is not a
complete SGLang Diffusion environment.

**Ordinary Torch/Diffusers:** OCI digest
`c16f4c749e2d9e96878875cdf6cc45cddda1d1a36fddd371dd6f2360f1b6e2a2`
(4,221,632,707 registry bytes, five gzip layers), then the same
Diffusers/Accelerate/numpy overlay as the native wheel recipe. Official
base build 73.41 s, overlay 16.27 s (prepare 4.02/install 0.499/bytecode
2.33 s). Native dependency layer 29.47 s (resolve 0.381/prepare 14.64/
install 1.70/bytecode 2.54/save 4.50 s). Both actual CPU audits imported
all six components, confirming torch 2.7.1+cu128, torchvision 0.22.1+cu128,
torchaudio 2.7.1+cu128, Diffusers 0.33.1, Accelerate 1.6.0, numpy 1.26.4,
compiled CUDA 12.8, x86_64. Python 3.11.13/3.11.18 respectively, inventory
130/56 packages, different inventory hashes. In this sample Slim was
68.74% faster for first observed builds with substantially fewer installed
packages. This is a strong reason to prefer a verified wheel recipe for
ordinary code, not a universal cold GPU performance rule.

The four initial base recipe runs completed their image and repeat
observations, but a multiline Dockerfile audit command failed parsing
before any package imports. One approved corrective audit per existing
base ID only was attempted, bounded to 120 s and never reimporting bases.
Three actual audits passed; the vLLM OCI audit failed due interpreter
alias. The harness now uses a single physical command line and discovers
an existing Conda/venv/python/python3 binary; no extra vLLM/SGLang
acceptance was launched. Initial receipt failure states were preserved,
not rewritten as successes based on the corrective checks.

| Arm | Original app | Base recipe image / actual source base | Corrective audit app (if any) |
| --- | --- | --- | --- |
| vLLM OCI | ap-lDHzK08HKEg4eIgcytzdzw | im-cQG9FWQak0lXuzn3m11IuD | ap-fb9XFBcpgvenF1geKFcsxA |
| vLLM wheel | ap-bgselGLM6BNJ5XAT2q4PFP | im-0plTFtHDgcbE15aHud8Meh | ap-4h5qjc6OOqxWScOZLksdwb |
| SGLang OCI | ap-Y8NcAWOqtCtZIK18esK5Dz | im-MV3AesNJ8AaoYtFvLuK96Z (source only) | None |
| SGLang wheel | ap-EOESymuwRAxduqmXKAQScs | No completed image | None |
| Torch OCI | ap-6qkdCSZYohEo5Ys26JSKCQ | im-rTAEV9bXNqwWbCXfOjOYJg | ap-qnbfS0Xq9FKBrMQJHGf270 |
| Torch wheel | ap-js8DoSPgWuHWEBWSoFbBWJ | im-lLQtEBlw1D0uRCEVCscGh8 | ap-XRNQykBix0yGKtzDhDglSZ |

Source commits: initial base `f9f30d653ad7f3af719b34449be70a6e59e8c7d1`,
SGLang/new audit `f3b52203be49788d5cce5bdc9f2c8b478475c3bd`,
Torch corrective `b0c28226183b36ec2d089b9f3038c36f826bfb49`.
All used the same tracked recipe manifest hash
`a3d03ed3f0b1f95449e9f9328a8826496f40bcab32b201646c7822591c2f5fc5`.
Exact evidence files on PC2:
`D:/tmp/modal-recipe-1227-<arm>/report.json`, sibling `.log`, and
`<arm>-audit/report.json` for the four corrective checks. The SGLang
remote log recovered after disconnect is
`D:/tmp/modal-recipe-1227-sglang101-oci.remote.log` (SHA-256
`5e5fef6ca9da09f3fe0f82b83e7ac352f6520389dff59ddb71131a1256267fba`).
Independent final exact app check at 20:32:25 UTC+08 confirmed all ten
owned apps stopped/tasks0/own containers empty; no GPU or model ran.
No production defaults changed.

## Safe rollout

1. Run `uv run python -m unittest discover -s tests -q`.
2. Try either candidate recipe in an isolated benchmark App without replacing production.
3. Verify installed package versions, CUDA compatibility, engine health and
   real generation using the existing model cache. Compare against the pinned
   registry baseline using identical GPU, input and model fingerprint.
4. If using GPU snapshots, test a new capture and subsequent restore before production
   rollout; do not reuse the old deployment's snapshot.
5. Deploy one service at a time when no active remote work would be interrupted.

If either alternative fails, keep the working baseline. A snapshot is not a prerequisite
for every release: test this separate optimization only when eligible and justified.

## Verified native builds (2026-11-24)

### MOSS Image — GPU generation verified

- Build: Modal Debian Slim / Python 3.12, vLLM and vLLM-Omni 0.32.0,
  CUDA 13.0; FlashInfer 0.7.0.post1 cubin and SM120-family JIT cache.
- Native image ID: `im-juhvjUTgxUwuck7NUsTSqH`. Cold dependency and kernel
  layers took 65.60 s and 89.37 s in separate builds; environment layer 7.55 s.
  Their sum is not a controlled single-run cold build measurement.
- Ephemeral GPU test reused the existing `model-store` cache, fingerprint
  `43e836eac25c9650d16b4f5f12999d2aa3f0237d820b64f6b11e03d396e3cf2c`.
  RTX PRO 6000, seed 42, 1024x1024, 50 steps; engine time 14.66 s,
  3.48 step/s, model loading 25.3364 GiB, 32.13 s. Engine initialization
  73.65 s, gateway initialization 3.04 s. HTTP 200; PNG decoded and
  its dimensions and SHA-256 verified against the published record.
- Output: `validation/moss-native-1705ea226874/001.png` (3,147,861 bytes),
  SHA-256 `0217fbc47851812753c492de9a5b747e8dd5981b6e611ea28330f21c923bd9e5`.
- [Modal run](https://modal.com/apps/zhangchenzer/main/ap-1u8PY44KRR8verwtsFLpPJ).
- Warm inference matches the historical 14.66 s engine result but the runs
  are not a controlled A/B test. Ephemeral apps disable GPU snapshots;
  production snapshot/restore and cold registry comparison remain unverified.
- Optional causal-conv1d and flash-linear-attention reported reference fallback.
  Do not add a speculative incompatible binary or claim that all runtime JIT
  has been removed. The current tested generation latency is already comparable.

### SGLang — official binary-only dependency image verified

- [Stable PyPI release](https://pypi.org/project/sglang/): 0.5.23 (2026-10-30).
- [Official nightly release](https://github.com/sgl-project/whl/releases/tag/nightly-2026-11-24-1173264b58):
  `0.5.24.dev20261124+g1173264b58`, CPython 3.12, x86_64 manylinux_2_39,
  46,280,354 bytes, SHA-256 `3c4e8dfb13c18bf3bf685f9029c0143a9ae74fe5c4124e7076f558f0ed2e6596`.
- Native dependency layer `im-TTxkkREqHet2Bz4lJr5LoV` built in 133.16 s;
  metadata-verification image `im-h8qVE5pIRzWHrAoTKZoCSF` built in 6.09 s;
  complete client wall time 152.42 s. uv resolved 235 packages, installed 234
  via wheels with `--only-binary=:all:` (no source distribution builds).
- Installed `torch==2.14.1+cu130`, `sglang-kernel==0.4.11+cu130`,
  `sgl-deep-gemm==0.2.9+cu130`, `sgl-fa3==0.1.0+cu130`,
  `sgl-flash-mla==1.0.5+cu130`, `sgl-deep-ep==0.1.3+cu130`,
  `flashinfer-python==0.7.4`. The installed wheel contains MiniMax H3 Image
  pipeline configs and tests, plus the Pika Flex test module.
- The previous MiniMax Git pin is on a divergent history. Do not infer model
  or overlay compatibility from a successful package build. Existing Pika
  and MiniMax cache manifests passed preflight without downloading weights.
- [Installation guide](https://docs.sglang.ai/docs/get-started/install),
  [official CUDA wheel index](https://docs.sglang.ai/whl/cu130/).

The shared builder supports optional `uv_extra_index_url` (HTTPS wheel index)
and `uv_only_binary: true` (reject source distributions). For official Nightly
wheels, use an immutable direct URL with its SHA-256 fragment, not floating
`--pre` or `git+main`. Strict binary mode is opt-in: MOSS has a pure-Python
openai-whisper source distribution but no observed vLLM/PyTorch CUDA source build.
Use the same dependency recipe for Pika and MiniMax so Modal can share cached
layers; preserve their model-specific command, cache and request contracts.
Pika CPU overlay materialization is a separate compatibility boundary and is
not automatically replaced by a GPU engine-wheel test.

### SGLang native recipe

The two GPU services use the same verified dependency layer. The following
fields show their common installation recipe; the model.json files also include
the CUDA library layout fix below, plus FFmpeg for Pika only. These are the
default repository configurations, not an approval to replace live deployments.

```json
{
  "image": "debian_slim",
  "python_version": "3.12",
  "uv_packages": [
    "sglang[diffusion] @ https://github.com/sgl-project/whl/releases/download/nightly-2026-11-24-1173264b58/sglang-0.5.24.dev20261124%2Bg1173264b58-cp312-cp312-manylinux_2_39_x86_64.whl#sha256=3c4e8dfb13c18bf3bf685f9029c0143a9ae74fe5c4124e7076f558f0ed2e6596"
  ],
  "uv_torch_backend": "cu130",
  "uv_extra_index_url": "https://docs.sglang.ai/whl/cu130/",
  "uv_only_binary": true,
  "env": {
    "CUDA_HOME": "/usr/local/lib/python3.12/site-packages/nvidia/cu13"
  }
}
```

The first Pika GPU attempt failed during the DeepGEMM import because CUDA_HOME
was absent. MiniMax's generic CLI selected the LLM fallback instead of the
diffusion backend. A CPU inspection of the exact native dependency image
confirmed NVIDIA wheel-provided nvcc, CUDA headers and libcudart at the
CUDA_HOME above; no external CUDA toolkit image is needed for path discovery.
Use the explicit diffusion CLI
`python -m sglang.multimodal_gen.runtime.entrypoints.cli.main serve`
to expose backend startup failures instead of silently falling back to LLM.
Keep the CUDA path coupled to the selected Python minor version and verified
wheel layout. Do not assume arbitrary GPU architectures have the same kernels.

Audit: [CUDA wheel inspection](https://modal.com/apps/zhangchenzer/main/ap-01nGkMicgQRCHJtA5ua0EU).

### SGLang runtime findings

- [Pika initial attempt](https://modal.com/apps/zhangchenzer/main/ap-834xmrucl6IiQ3cetidaop)
  and [MiniMax initial attempt](https://modal.com/apps/zhangchenzer/main/ap-67ZRta1iPfitPLw8ae1iTA)
  did not pass startup. Subsequent corrected runs are recorded below.
- [Pika CUDA-path retest](https://modal.com/apps/zhangchenzer/main/ap-TRyiHdBYTN4CQfM31zfHjt)
  recognized `PikaH3FlexPipeline` and initialized its CUDA worker, but the
  pipeline requires system ffmpeg and ffprobe. Pika-only build command:
  `apt-get update && apt-get install -y --no-install-recommends ffmpeg && rm -rf /var/lib/apt/lists/*`.
  A separate [CPU media-image test](https://modal.com/apps/zhangchenzer/main/ap-9vQ4AcE84LexoRezfF0L3y)
  installed and executed both ffmpeg and ffprobe 7.1.5 successfully. The
  corrected full Pika GPU pipeline passed in the follow-up run below. These media
  executables are not GPU kernels and should not be added to every image
  without need.
- [MiniMax CUDA-path retest](https://modal.com/apps/zhangchenzer/main/ap-WpFpJ2rI0bYu5ljOFKWq0K)
  loaded all components and returned HTTP 200 on engine and gateway health
  (engine 195.67 s, end-to-end startup 198.68 s, no snapshot). The fused
  QKNorm+RoPE JIT kernel attempted nvcc compilation and failed to link
  `-lcudart`: the wheel has `lib/libcudart.so.13`, while that build searched
  `lib64`. The real 1024x1024, six-step request failed with HTTP 500 at the
  required QKNorm JIT kernel. No image was produced.
  A separate [CPU CUDA linker audit](https://modal.com/apps/zhangchenzer/main/ap-FlRm9ZI528wLeF8Y5Ac57W)
  verified that the original wheel has neither lib64 nor the unversioned
  libcudart.so link. Creating both links allowed c++ to compile, link and
  execute a small CUDA runtime version probe without downloading a toolkit.
  Build command for this exact Python/CUDA wheel layout:
- Targeted offline regression: 11 image-policy and 16 service tests passed;
  full unittest discovery did not finish within a 90-second execution cap.

```sh
set -e
CUDA_ROOT=/usr/local/lib/python3.12/site-packages/nvidia/cu13
test -f "$CUDA_ROOT/lib/libcudart.so.13"
test -e "$CUDA_ROOT/lib64" || ln -s lib "$CUDA_ROOT/lib64"
test -e "$CUDA_ROOT/lib/libcudart.so" || ln -s libcudart.so.13 "$CUDA_ROOT/lib/libcudart.so"
```

The linker probe and both corrected real GPU generations passed. Treat the
links as a targeted compatibility fix, not proof that all kernel compilation
has been eliminated. Some specialized kernels still use runtime JIT; retain
published precompiled kernels where available. Both model.json files now
select the verified native image recipe. GPU snapshot capture/restore and
full production workload acceptance remain deployment gates.

### Corrected native GPU acceptance (2026-11-24)

Both tests reused the existing model-store cache, used an RTX PRO 6000 and
disabled snapshots. Pika also disabled startup warmup for this smoke test;
its existing default warmup policy was retained in the repository config.
Both images share the exact immutable SGLang wheel and CUDA library-layout
fix. Pika alone installs FFmpeg/ffprobe.

| Metric | MiniMax H3 Image | Pika H3 Flex |
| --- | --- | --- |
| Engine initialization | 177.54 s | 111.61 s |
| Full service initialization | 180.55 s | 114.62 s |
| First generation (engine) | 60.26 s | 65.00 s |
| Output | 1024x1024 PNG, six steps | 864x480 H.264 + AAC MP4, 5.167 s, six steps |
| Output validation | Decoded PNG and SHA-256 | FFprobe video/audio streams and SHA-256 |
| Result | PASS | PASS |

- [MiniMax GPU run](https://modal.com/apps/zhangchenzer/main/ap-qkyAXMiJ0xGbGhsmddgLZT).
  Output: validation/minimax-native-fixed-ab64351b1664/001.png,
  3,147,060 bytes, SHA-256 65667aca50d644711dbd57ba98844da005c1fd9b726b2a666d9a0f2958cd6a6e.
- [Pika GPU run](https://modal.com/apps/zhangchenzer/main/ap-iKgq1lcoFaMCSgYknu8RDQ).
  Output: validation/pika-native-fixed-c52dd6dc22e3/001.mp4,
  728,698 bytes, SHA-256 6465b36f6ee52e915899c285af48ac63268ee4416bb35a6502330c1b34b87f3f.
- After updating the two model.json files, 10 image-policy tests and 16
  model-service tests passed. Pika's CPU Overlay materializer keeps its
  separately pinned source implementation; the GPU test validated loading
  existing materialized weights, not rebuilding the Overlay.
- These are first-request smoke tests, not controlled performance comparisons,
  full-resolution/first-last-frame tests, or snapshot restore tests. Live
  deployments were not replaced.

### Qwen3.8 Pi external backend

The active deployment lives in the separate
[Qwen3.8 SGLang backend](https://github.com/xiaoqianran/Qwen3.8-27B-RTX-6000-PRO-SGLang-DSpark).
The native nightly image passed all four DFlash2 runtime import checks and
all seven checked CLI flags in a [CPU audit](https://modal.com/apps/zhangchenzer/main/ap-KQwW0o8XpX9YWGeiL0jaJM).
The [read-only model preflight](https://modal.com/apps/zhangchenzer/main/ap-HFJqCNNREM9ak2LhpGcWhi)
could not find qwen38-27b-model-store in the current main environment. No
weights were downloaded and no Qwen GPU was allocated. The external
backend's validated DFlash2/Pi LoRA image selection and the archived
vLLM model.json remain unchanged.

### Three-model native deployment acceptance (2026-11-25)

After upgrading modal-benchmark to 0.4.2 (6844a17), all three media services
passed three real GPU generations each on RTX PRO 6000 using the native
Debian Slim / Python 3.12 image recipes and existing model-store weights.
MOSS reused its verified deployment; Pika and MiniMax were deployed or
updated after their deployment signatures were checked. No model weights
were downloaded and no outputs were archived to Hugging Face.

| Service | Execution 1 (s) | Execution 2 (s) | Execution 3 (s) | Client wall 1 (s) | Client wall 2 (s) | Client wall 3 (s) | Result |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| moss | 15.49 | 15.17 | 15.11 | 125.82 | 27.09 | 21.51 | 3/3 PASS |
| pika | 25.54 | 25.36 | 25.98 | 320.92 | 32.38 | 31.40 | 3/3 PASS |
| minimax | 68.49 | 7.33 | 7.52 | 296.61 | 18.33 | 17.65 | 3/3 PASS |

- MOSS: three 1024x1024 PNG images, 50 steps.
- MiniMax: three 2048x1152 PNG images, six steps.
- Pika: three 864x480 MP4 videos, six steps, requested five seconds;
  actual duration 5.167 s, H.264 at 24 FPS and AAC at 32 kHz.
- Nine independent prompts with fixed seeds; all nine local outputs matched
  the remote SHA-256 and byte counts. All six PNGs decoded with Pillow; all
  three video and audio streams decoded end-to-end with FFmpeg.
- Temporary PC2 outputs and per-request receipts: `outputs/temp-smoke-042-20261125/`.
  Generated artifacts remain local and are not part of this commit.
- Execution time includes generation and server-side result persistence;
  client wall time also includes scheduling, initialization and transfer.
  The first request is not an isolated cold-start measurement. GPU snapshots
  were enabled and the scaledown window was 30 s; independent snapshot
  restore timing and subjective output quality were not evaluated.
- Acceptance applies to the deployments used in this run, not subsequent
  uncommitted runtime changes or a full cold-cache model download.


## Unified GPU acceptance

Use the existing deployment and model configuration, not a separate test
runtime. First prepare the intended deployment using the normal rollout path.
The following commands are explicit acceptance runs and generate real media:

```bash
# All four media services, two sequential generation requests per service,
# and one cloud-reference image edit for each editing-capable service.
uv run python -m tools.test_gpu_inference

# Quick validation of the two Omni services (currently cu130).
uv run python -m tools.test_gpu_inference moss minimax-omni --rounds 1

# Strict acceptance of the current official cu130 configuration.
uv run python -m tools.test_gpu_inference --require-cuda cu130 --require-restore
```

The runner shares the existing batch submission helper and Volume result
integrity utilities, records durable call IDs and exact deployment versions,
streams and verifies hashes, decodes images and complete video streams, and
uses the first generated cloud image as the edit input. Video acceptance
requires ffprobe and ffmpeg on PATH. Default concurrency is two services;
each service's operations remain sequential. No automatic retries or
deployment changes are performed by the test runner.

Reports are written to a unique ignored .runtime/gpu-smoke directory. An
incomplete run exits nonzero; inspect the individual batch receipts before
any deliberate retry. A timeout or lost reply is not proof that a GPU call
was cancelled. First/subsequent request timings are not asserted to be
cold/warm timings; the live deployment diagnostic records snapshot and
resource evidence for the probed container. --require-restore requires a
positive restore receipt for snapshot-enabled models, but does not force
container termination. Expected package versions are recorded from the
exact deployment lock, not measured from the running engine's environment.

## Opt-in versioned dependency Image lifecycle (2026-12-29)

The default service deploy path is unchanged. For an independently approved
build, prepare only the common dependency image and get a locally stored receipt:

```powershell
$env:MODAL_PROFILE = "zhangchenzer"
$env:MODAL_ENVIRONMENT = "main"
uv run python run.py image plan image-006 --profile vllm --modal-profile zhangchenzer --environment main
uv run python run.py image build image-006 --profile vllm --modal-profile zhangchenzer --environment main --output flux-deps.json
# The preceding command is a plan only. Add --execute for the approved CPU build.
uv run python run.py image verify image-006 --profile vllm --receipt flux-deps.json
uv run python run.py deploy image-006 --profile vllm --image-receipt flux-deps.json --dry-run
# Omit --dry-run only to authorize a real deployment.
```

The build uses the same dependency recipe, with no model weight Volume or
application source mounted. It writes a recipe identity marker into the
dependency image, builds independently using Modal Image.build, then reads
that marker from Image.from_id in a bounded network-disabled CPU Sandbox.
Only after the check succeeds does it publish a **new private versioned
name**, reusing the existing exact-name/ID readback implementation.
Existing names are never intentionally overwritten; choose an explicit new
name when rebuilding a recipe. Modal does not provide a compare-and-swap
tag publication guarantee, so serialize publication of a given name.
The SDK 1.7.1 named image lookup is performed through the official CLI,
not an eager hydration of Image.from_name. Runtime uses only the verified
immutable Image ID. The deployment still applies current model environment
variables and mounts local source/config with copy=False, but does not
repeat the dependency commands. Custom model entrypoints are excluded.

Recipe identity includes the immutable OCI base (or explicit Python-minor
Debian Slim), dependency/order/command configuration, exact referenced lock
bytes, declared GPU target, local builder implementation and Modal SDK
version. A changed model revision, runtime env or pure application source
does not alone invalidate a dependency recipe. If a dependency command
depends on an external mutable artifact, pin it explicitly; a recipe hash
is **not** a filesystem content SHA, signed attestation, guarantee of
identical outputs on a clean rebuild, or GPU ABI certification. Retain the
immutable Image ID of a successful build. Use only receipts you created
and trust; the receipt cannot turn an arbitrary Image into a verified
artifact. The explicit deploy path rejects missing/mismatched recipe,
profile, environment, marker receipt or named-ID readback with no fallback
to the expensive source build. An optional receipt never changes existing
production manifests or deployment identities.

### Explicit build-command cache (not a GPU kernel cache)

A pre-existing dedicated Volume V2 named compiler-cache-* may be selected
with --cache-volume during an explicit image build. Use one writer at a
time for a namespace. Build-command layers mount it only at build time,
and receive UV_CACHE_DIR, PIP_CACHE_DIR and CCACHE_DIR under a namespace
derived from the full recipe identity and declared target GPU. It is not
the model-store or delivery-store, is not mounted into inference containers,
and is not a substitute for the benchmark's actual driver/runtime/compiler
GPU cache identity. A changed lock, build command, toolchain/SDK, GPU
target or builder implementation produces a new namespace.

This provides storage to commands that honor those variables.
CCACHE_DIR alone does **not** install ccache, wrap a compiler or enable a
cache hit. Existing uv_pip_install layers retain their normal Modal
dependency-layer caching: the SDK method does not accept Volume mounts.
No project-wide uv_sync replacement is performed because the root Python
lock does not encode the remote engine ABI/hashes. The official SDK
Image.run_commands(volumes=...) and copy=False source mounts are used as
documented. A cache hit, actual compile time improvement, and cross-GPU
kernel validity need separate workload validation.

### Small real CPU acceptance

Using Modal SDK 1.7.1 in zhangchenzer/main, a tiny Debian fixture built
three layers and verified the immutable marker (13.003 s build+marker;
private publication RPC 0.312 s). The later stricter recipe identity
changed only the marker: existing dependency layers were cached, new marker
layer 1.31 s; build+marker 9.271 s, publication RPC 0.295 s.
A separate ephemeral Version 2 Volume probe demonstrated that one
Image.run_commands layer writes a file under the isolated namespace and
a second layer reads the exact bytes; the immutable image was then
checked in a CPU Sandbox (15.173 s overall). This is transport/invalidation
evidence, not actual ccache or GPU compiler speed.

Apps ap-NasucIIDxO54jnhFTN7YCb, ap-1Kx6meOaM2ApPe0PFjd2RB and
ap-sg89xIuQCA2jZeJUQCXEsq were independently verified stopped, owned and
account-wide container lists empty. Only the two temporary test tag
associations and one synthetic cache file were removed (not underlying
Images or production Volumes). No GPU or production deployment was started.

Official reference: https://modal.com/docs/reference/modal.Image ,
https://modal.com/docs/guide/images and
https://modal.com/docs/guide/named-images .

## Incremental compilation and reusable build artifacts (2026-12-29)

Preserve validated environment recipes. Rebuild only affected layers or native
extensions: stable OS, Python, CUDA and Torch first; separately pinned and hashed
native wheels next; engine imports/preflight next; application source, runtime
configuration and model weights outside expensive dependency layers whenever possible.
A change to an early Modal Image layer can invalidate subsequent layers. For genuinely
independent compilation, build each required extension as its own immutable wheel and
assemble verified wheels in the final image. Prefer compatible upstream wheels to
source compilation; use an isolated CPU builder if no compatible wheel exists.

Cache keys must cover source/dependency hashes, compiler and ABI, Python/Torch/CUDA,
actual target SM and build flags; one writer per key, publish only completed artifacts
with SHA-256 and logs. Separate Image-layer caching, native wheel caching, and
architecture/workload-specific runtime JIT/autotuning caches. Validate cache restore
in a fresh container; CPU imports alone are not proof of real-GPU correctness.
Do not force rebuild by default or replace a working environment on a cache miss.
Measure full build, incremental layers, repeated deployment, GPU startup and hot
inference separately. ccache/sccache and persisted JIT cache improvements require
separate measured validation; do not equate existing wheel reuse with proven compiler
cache speedup.

Lumine2 SASH retains the validated portable and wheel configurations, with source
as an explicit research path. Prefer explicit `--profile sash-wheels` for new
deployments, leaving the bare selector and existing App identity unchanged. The
portable incremental dependency layer took 9.89s, the wheel-specific incremental
layers 61.22s, and the source build was stopped at 18m22s (incomplete). The actual
PRO6000 hot direct-action P50 was 72.6065ms portable versus 66.8585ms wheels.
These are separate cached-base observations, not a controlled full-build or
compiler-cache benchmark. See the [Lumine2 SASH comparison](https://github.com/xiaoqianran/modal-vllm-sglang/tree/3a01656c0c8d653013c1e0c54f75f09cb0427aa1) and [Modal Skills](https://github.com/xiaoqianran/xiaoqianran-skills/blob/0d6adbdab7e5b0c02ac9a9a39bc18e7fe2561dc0/skills/modal-runtime/references/image-import.md#增量编译与可复用构建2026-12-29).
