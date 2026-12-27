# Vidu S3 Editing Pro (028, candidate only)

Native [SGLang Vidu-S3 cookbook](https://docs.sglang.io/cookbook/diffusion/GensPI/Vidu-S3).
Editing Pro quantized backbone/refiner, T5Gemma and Wan2.2 VAE are pinned in
`model.candidate.json`. This is not a production endpoint. Avatar/Mini
variants are not validated here.

## Reproduce

Select the intended Modal profile/environment. CPU download requires gated
T5Gemma access.

```bash
export MODAL_PROFILE=YOUR_PROFILE MODAL_ENVIRONMENT=main
python models/028-vidu-s3/download_model.py --workers auto --execute
python models/028-vidu-s3/acceptance.py --phase environment --profile YOUR_PROFILE --workspace YOUR_WORKSPACE --run-id vidu-env-v1 --output ./vidu-run/preflight.json --execute
# Only after reviewing CPU receipt and approving GPU cost:
python models/028-vidu-s3/acceptance.py --phase gpu --profile YOUR_PROFILE --workspace YOUR_WORKSPACE --run-id vidu-edit-v1 --preflight ./vidu-run/preflight.json --output ./vidu-run/receipt.json --execute
```

Exactly one B200, one invocation, no fallback, zero retries, no permanent
deployment. The temporary symlink view reuses prepared weights without
copying 134GB. Pinned upstream OCI is a compatibility reference, not a
replacement for preferred self-configured precompiled wheels.

## 2026-12-27 acceptance

* CPU: 45 files, 133,988,137,681 bytes, 61.079s download; inventory fingerprint
  `c9b6b698b6a4c634b424b17b3c003d38dc973c608973c239f787a6416aa692cf`.
  Initial environment/fixture check on SGLang 1.0.1 passed. GPU inventory
  check passed (2.144s).
* GPU: app `ap-fDa7gnUCuTakT38iLZyk22`, call
  `fc-01MAW2D9E89H63G0F6RCXCM4EB`. Single B200; all five components loaded.
  Backbone 68.79GB GPU, refiner 4.83GB GPU, VAE 0.41GB GPU,
  T5 encoder 17.21GB host mmap. Available GPU memory 177.75GiB initially,
  about 103GB after load (engine values, not peak VRAM).
* Native stage durations: text 4.708s, media 0.069s, visual encoding 8.150s,
  backbone 48.3523s, refine/decode 21.8865s; sum 83.1658s. Output saved.
* **Partial pass / CLI finalization failure:** upstream perf logger
  `get_git_commit_hash()` assumed `sglang.__file__` was a path,
  but it was None. CLI exited 1 after save; NOT an end-to-end API pass.
  Peak VRAM and cgroup receipt were not returned.
* Output recovered from Volume, fully decoded locally: silent H.264
  832x1248, 48 frames at 24fps, 2.000s, 492,701 bytes,
  SHA256 `19f2edf2ad82a459a7bff523ad8918ca0053df52d44e66ab8c347128d374f172`.
  All 48 decoded frames distinct at 64x64 sample, pixel range 0-255.
  Original synthetic testsrc2 silent 128x192, 48 frames, SHA256
  `60cef6f2e0949b3bc0651ca091bd3bc3478bb12f4d78e81f80b47c9c06eba103`.
  This verifies artifact creation, not general editing accuracy.
* Fix: upstream supports `SGLANG_GIT_COMMIT` and `SGLANG_PERF_LOG_DIR`.
  Pass both locally per invocation using pinned source revision
  `48602b700b00aab999a28a1925c8012bec4c604a`. CPU-only test on same OCI
  reproduced namespace TypeError and verified both overrides, app
  `ap-g7XkhXifKxtol3SejLsvaO`, call `fc-01MAW2Q21EHBYDGP0HM7AXDT20`.
  Post-fix GPU E2E is not verified; no automatic GPU retry.
* Observed GPU container-start to app-stop interval: 229s (23:37:56 to
  23:41:45 UTC+8), not provider-billed GPU time. At official
  [Modal Functions rates](https://modal.com/pricing), assuming that whole
  interval billed at B200 rate, GPU-only estimate $0.477; 8 requested CPU
  cores and 128GiB RAM estimate $0.024 + $0.065, combined $0.566. CPU
  preparation/build/storage costs separate, actual invoice unknown.
* Future failed CLI runs preserve failed receipt, available telemetry,
  partial artifact digest, and propagate failure. All owned apps stopped.
  Existing deployments unchanged.
