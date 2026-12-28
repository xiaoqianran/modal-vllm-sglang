# Lumine2 SASH packaging options (2026-12-29)

Three packaging choices do not imply three inference engines. All execute the same pinned SASH source and model. Keep the accepted model configuration as the production default; this file documents an opt-in CPU-only wheel acceptance route.

- Native: build flash-attn 2.8.3 and causal-conv1d 1.6.2.post1 from source. Build time is a cost, not an inference benchmark.
- Portable: the upstream fallback avoids these compiled modules, using portable Triton/SDPA and CuTeDSL. Community Docker deployment [immutable revision f615690](https://github.com/UNSaWEN/Lumine2/tree/f615690961b6f99f2ff0e2cad8382137f8ee6852) uses this same approach. Its compose default is `lumine2-sash:local`; no releases/workflows or published immutable full Lumine2 OCI image were found. The previous RTX 5090 smoke reused cached runtime. Fresh standard Docker and physical TP2 remain unverified.
- Prebuilt wheels (experimental): exact hash-gated versions of both extension dependencies, no source build. The upstream model, torch==2.12.0, torchvision==0.27.0, CUDA 13.0 and CPython 3.13 are unchanged. The Astral causal wheel was compiled with torch2.12.1; the wheel requires torch==2.12.*. The CPU load gate passed on 2.12.0, but no kernel is certified until a real GPU test.

## Reproduce CPU-only acceptance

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

Image reuse and package-cache state differ from a full cold build, so these figures are not an apples-to-apples cold image comparison. Neither kernel speed nor GPU numerical correctness was measured. Benchmark both recipes on identical hardware, inputs, prompt/caches, and model revision under separate authorization before changing production defaults.
