# Lumine2 SASH packaging options (2026-12-29)

Three packaging choices do not imply three inference engines. All execute the same pinned SASH source and model. The portable recipe remains the family default to preserve existing deployment identity, but the GPU-validated wheels profile is recommended for new deployments based on the measured lower direct-action latency. All three are directly selectable native SASH deployments sharing the identical weight cache. The container recipe does not add a new engine.

- `sash-source`: build flash-attn 2.8.3 and causal-conv1d 1.6.2.post1 from source. Build time is a cost, not an inference benchmark.
- `sash-portable` (default): the upstream fallback avoids these compiled modules, using portable Triton/SDPA and CuTeDSL. Community Docker deployment [immutable revision f615690](https://github.com/UNSaWEN/Lumine2/tree/f615690961b6f99f2ff0e2cad8382137f8ee6852) uses this same approach. Its compose default is `lumine2-sash:local`; no releases/workflows or published immutable full Lumine2 OCI image were found. The previous RTX 5090 smoke reused cached runtime. Fresh standard Docker and physical TP2 remain unverified.
- `sash-wheels` (CPU and one-GPU validated): exact hash-gated versions of both extension dependencies, no source build. The upstream model, torch==2.12.0, torchvision==0.27.0, CUDA 13.0 and CPython 3.13 are unchanged. The Astral causal wheel was compiled with torch2.12.1; the wheel requires torch==2.12.*. The CPU load gate passed on 2.12.0, followed by the native GPU kernel smoke and synthetic action-session acceptance below.

## Unified selector (same family, independently scoped App names)

```bash
uv run python run.py inspect language-005
uv run python run.py deploy language-005 --profile sash-portable --dry-run
uv run python run.py deploy language-005 --profile sash-wheels --dry-run
uv run python run.py deploy language-005 --profile sash-source --dry-run
```

Omit `--dry-run` only with specific deployment authorization. All three keep
Proxy Auth, one stateful session/one container, 128K, native FP8 KV/MTP and the
same pinned 19.33GB checkpoint. Never attach these routes to the stateless
multi-user language gateway. The portable default avoids the external C++
extensions; official CUDA 13.0.2 devel remains the common base. The community
Docker fork is packaging-equivalent to portable, not a separate tested engine
or a published image. We prefer a cached Modal Image built from the verified
recipe rather than adding another untested deployment or changing OCI source.

## Reproduce CPU-only acceptance

Portable: `uv run modal run models/language-005-lumine2-sash/preflight.py`

Source: `uv run modal run models/language-005-lumine2-sash-source/preflight.py`

Wheels:

`uv run modal run models/language-005-lumine2-sash/preflight_wheels.py`

Use authenticated approved Modal profile, and set `PYTHONUTF8=1` on Windows. This script does not mount weights or request a GPU. It uses a short-lived app and explicit bounded CPU function. Native imports are checked separately from the official imports-only gate. No production routes or auth are altered.

Wheel provenance: [FA2 v0.9.17](https://github.com/mjun0812/flash-attention-prebuild-wheels/releases/tag/v0.9.17) workflow source builds 2.8.3 against torch2.12.0, CUDA 13.0. [Astral v1.6.2.post1-r2](https://github.com/astral-sh-build/build-causal-conv1d/releases/tag/v1.6.2.post1-r2) publishes the exact package version and matching index digest. Each download is SHA256 verified before installation; install uses --no-deps and cannot replace torch. The newer 1.7.0 wheel is intentionally not selected.

## Actual CPU acceptance result

Profile zhangchenzer, SDK1.7.1; App `ap-o5V4bSIxPcG4NpQN0RDpUT`. CPython3.13.17, torch2.12.0+cu130, GPU invisible. After reusing the existing base dependency layers, both SHA-checked wheels installed; official import check selected FA2 and native module imports both passed:

| Incremental phase | seconds |
|---|---:|
| FA2 wheel download/installation/image save | 36.01 |
| causal-conv1d wheel download/installation/image save | 5.75 |
| Official imports-only gate | 17.31 |
| Environment layer | 2.15 |
| Sum incremental image layers | 61.22 |
| Local CLI wall time including function call | 87.99 |

Image reuse and package-cache state differ from a full cold build, so these figures are not an apples-to-apples cold image comparison. The CPU acceptance alone does not establish GPU correctness or speed. The subsequent single-PRO6000 result is reported separately below.


## Portable GPU result (one authorized GPU only)

App `ap-H6EhbmjPQcTSveeOqnEMiK` (stopped; owned/account container lists empty).
PRO6000 Blackwell SM120, 188 SM, 97,887 MiB, driver 620.70.10.
Upstream kernel smoke explicitly passed the SM120 CuTeDSL FP8 FMHA and overall
GPU check. Checkpoint fingerprint
`a931ddf75b301b2ca34896ce971403676a9e694c84f6dcc26e53731c3c7cf6da`.

| Measured stage | Result |
|---|---:|
| Weight download, four CPU writers | 43.063 s (19.33 GB) |
| Portable dependency image layer, cached common base | 9.89 s |
| Official GPU kernel smoke | 26.575 s |
| Cache full inventory check | 1.790 s |
| Server/model initialization to ready | 84.044 s |
| of which native JIT warmup | 40.36 s |
| First real synthetic frame (local server HTTP) | 318.341 ms |
| 12 warm action responses P50 / P95 | 72.607 / 85.036 ms |
| Peak sampled device memory | 14,915 MiB |
| Whole GPU function incl reset/idle checks | 125.069 s |

All official action parse validations passed; overlapping requests were
HTTP 200 and 409, explicit and changed-system reset and 10 second idle reset
passed. These trials were synthetic room JPEGs and did not execute OS-level
input. All 12 warm responses omitted thoughts, so the latency is **not** a
long reasoning benchmark, public network measurement, game task success,
or proof of sustainable 5Hz under every workload. 128K capacity was
reported; complete full-context workload not tested.

The native source compile was stopped after 18m22s because portable passed:
causal-conv1d compiled, FlashAttention had not completed.
It is not a measured completed build. The hash-checked wheel route passed native CPU imports and the separately approved GPU comparison below. The CPU source compile was not a completed timing result.

Optional one-GPU reproducibility (only with explicit approval; existing
verified Volume cache required):

```bash
uv run modal run models/language-005-lumine2-sash/acceptance.py --output portable-result.json
# Set LUMINE_ACCEPTANCE_PROFILE=sash-wheels or sash-source to test another
# explicitly authorized candidate; never automatically run the variants.
```


## Precompiled wheel GPU comparison (separately approved, 2026-12-29)

App `ap-AzjwKbYBYMMT3zLkOxeN9Y`, stopped at 07:54:18 UTC+08; exactly
one PRO6000 requested and allocated. Owned and account-wide container lists
were empty after completion, and the existing model/delivery Volumes were
unchanged. No public deployment was created.

Same pinned source and model, cache fingerprint, benchmark worker, synthetic
first frame and all 12 hot frame SHA256s. Both GPUs report SM120, 188 SM,
97,887 MiB, driver 620.70.10, but **different physical GPU UUIDs**. Wheel
recipe selected native FA2 and causal-conv1d; official SM120 CuTeDSL FP8 FMHA
and overall GPU smoke passed. All seven acceptance gates passed.

| Same test protocol | Portable | Wheels |
|---|---:|---:|
| Official kernel smoke | 26.575 s | 23.889 s |
| Cache inventory check | 1.790 s | 0.410 s |
| Engine to ready | 84.044 s | 81.053 s |
| Native warmup | 40.36 s | 39.30 s |
| First real synthetic frame | 318.341 ms | 269.636 ms |
| 12 hot turns P50 | 72.6065 ms | 66.8585 ms |
| 12 hot turns P95 | 85.036 ms | 76.069 ms |
| Peak sampled VRAM | 14,915 MiB | 14,827 MiB |
| Whole GPU function | 125.069 s | 117.797 s |

The wheels run observed 7.92% lower hot P50 and 10.55% lower hot P95.
The 12 hot outputs contained no thoughts in either run; output token totals
differed slightly (233 vs 230) due to sampling. Cached image layers and
hardware differences prevent interpreting this as a controlled causal speed
measurement; it does not measure network latency or real gameplay task quality.

For a **new deployment** we recommend the validated wheels profile:

```bash
uv run python run.py deploy language-005 --profile sash-wheels --dry-run
# Portable fallback, preserving the original app identity:
uv run python run.py deploy language-005 --profile sash-portable --dry-run
```

The bare language-005 selector remains portable deliberately. Existing
deployment names and URLs are not redirected. Omit dry-run only for an
authorized deployment. No additional GPU runs are implied.

Evidence: wheels JSON SHA256
`ee0e8697813c5974faa6411389cc8a5f4132d654dc3e65006169c5abcbfa9c1c`;
wheels log SHA256
`129b8e9308c6ad4e13fddc37e399f329989c0002a162dddfcc454023e3efbd76`.
