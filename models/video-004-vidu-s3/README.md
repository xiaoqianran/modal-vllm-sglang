# Vidu S3 Editing Pro and Avatar Pro (028, candidate only)

Native [SGLang Vidu-S3 cookbook](https://docs.sglang.io/cookbook/diffusion/GensPI/Vidu-S3).
Editing Pro quantized backbone/refiner, T5Gemma and Wan2.2 VAE are pinned in
`model.candidate.json`. This is not a production endpoint. Avatar Pro is validated below; Mini variants are not validated.

## Territory gate

The [Vidu S3 community license](https://huggingface.co/GensPI/Vidu-S3/blob/main/LICENSE)
excludes the US, EU, UK, and Republic of Korea without separate written
authorization. Keep the acceptance CPU and GPU in the existing Southeast Asia
compute region; do not use unrestricted scheduling for these weights. This
alone does not certify data residency: the legacy shared Modal Volume and
asynchronous RPC payloads are stored in the US under
[Modal's data residency policy](https://modal.com/docs/guide/data-residency).
Do not execute the legacy download or acceptance commands until the applicable
license authorization or a compliant storage/transport path is established.

## Reproduce

Select the intended Modal profile/environment. CPU download requires gated
T5Gemma access.

```bash
export MODAL_PROFILE=YOUR_PROFILE MODAL_ENVIRONMENT=main
python models/video-004-vidu-s3/download_model.py --workers auto --execute
python models/video-004-vidu-s3/acceptance.py --phase environment --profile YOUR_PROFILE --workspace YOUR_WORKSPACE --run-id vidu-env-v1 --output ./vidu-run/preflight.json --execute
# Only after reviewing CPU receipt and approving GPU cost:
python models/video-004-vidu-s3/acceptance.py --phase gpu --profile YOUR_PROFILE --workspace YOUR_WORKSPACE --run-id vidu-edit-v1 --preflight ./vidu-run/preflight.json --output ./vidu-run/receipt.json --execute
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
  Post-fix Editing GPU E2E is not verified; no automatic Editing GPU retry. The later Avatar Pro run below validates the same perf logger override on real GPU.
* Observed GPU container-start to app-stop interval: 229s (23:37:56 to
  23:41:45 UTC+8), not provider-billed GPU time. At official
  [Modal Functions rates](https://modal.com/pricing), assuming that whole
  interval billed at B200 rate, GPU-only estimate $0.477; 8 requested CPU
  cores and 128GiB RAM estimate $0.024 + $0.065, combined $0.566. CPU
  preparation/build/storage costs separate, actual invoice unknown.
* Future failed CLI runs preserve failed receipt, available telemetry,
  partial artifact digest, and propagate failure. All owned apps stopped.
  Existing deployments unchanged.

## Avatar Pro: same 028, no duplicate common model download

Prepare the Editing cache above (CPU only). The Avatar add-on contains new
avatar backbone/refiner, audio VAE, and pinned wav2vec2. Both independent
cache manifests are validated; a temporary symlink view reuses model_index,
LightVAE, T5Gemma, and Wan VAE from the Editing cache. No marker or weight
files are overwritten. The acceptance fixture contract is 3s mono PCM16
48kHz WAV and PNG portrait; it does not define general Avatar duration limits.

```bash
python models/video-004-vidu-s3/download_model.py --variant avatar-pro --workers auto --execute
python models/video-004-vidu-s3/acceptance.py --phase environment --variant avatar-pro --profile YOUR_PROFILE --workspace YOUR_WORKSPACE --run-id avatar-env-v1 --portrait portrait.png --speech speech.wav --output ./avatar-run/preflight.json --execute
# Only after CPU receipt and explicit GPU budget approval:
python models/video-004-vidu-s3/acceptance.py --phase gpu --variant avatar-pro --profile YOUR_PROFILE --workspace YOUR_WORKSPACE --run-id avatar-pro-v1 --portrait portrait.png --speech speech.wav --preflight ./avatar-run/preflight.json --output ./avatar-run/receipt.json --execute
```

### 2026-12-28 Avatar Pro true single-B200 acceptance (PASS)

- Add-on CPU download verified 35 new files, 106,556,219,210B in 46.712s.
  Existing T5/Wan/LightVAE/model_index not downloaded again. Combined cache
  fingerprint `6b13a0ed71043d60b0c42631081c0c3c7e0392a5384922b331b83a62443721fa`.
  CPU preflight app `ap-vL7ADHnExOkA8PTP8eE4Oq` verified both inventories,
  portrait/speech digests, native CLI, and namespace perf logger fix.
- Source: generated fictional adult portrait, 576x768 (JPEG converted to
  PNG without altering decoded pixels), SHA256
  `bab67a2ed345eb683b91b89efb5fb61e45546587033857e095854fe4ef6b4df4`;
  original ordinary Windows SAPI speech "Hello! Nice to meet you.", tail
  silence trimmed to 3 seconds, SHA256
  `9315218c23ccb3a2c6ae64072e5544ffd872881a3b67291e587344390e062492`.
  Two caption intervals 0-1.5s and 1.5-3s, seed42, native 3 steps.
- GPU app `ap-inlc8kG7PX18qeZ4P3DQCG`, call
  `fc-01MAW40PSPE79ZRY5JHQQ24QNZ`; exact one NVIDIA B200, driver620.70.10,
  183,359MiB total. Peak sampled 164,182MiB (299 samples), engine
  peak reserved 162,706 MB; T5 encoder host mmap 17.21GB. Cgroup RAM peak
  unavailable. Backbone 71.87GB, refiner9.54GB, Wav2Vec0.18GB,
  DAC audio VAE0.33GB, video VAE0.41GB. All seven modules loaded.
- CLI full cold run 309.062s, remote function 310.318s. Native generation
  reported 111.72s; engine metrics 111.246s. Text5.1255s, audio1.0644s,
  media0.0485s, vision1.8864s, backbone75.2210s, refine/decode27.8950s.
  Native perf JSON and final receipt both returned successfully.
- Actual MP4 896x1184, 73frames, 24fps, 3.041667s H.264 + AAC stereo 48kHz
  audio3.041s, 738,164B, SHA256
  `6f76f647816a72c41f7a60573fed8fd51bd4146a272b36fc2e2ca9ed6edf315a`.
  Whole output decoded; local copies of both inputs and the receipt verified.
- Visual 12-frame contact sheet: recognizable stable facial identity, mouth
  opens and rounds with voiced sections, smile persists during pauses and
  lips close again near the end. Colored background glitch blocks visible
  from around 1.5s, especially 2.25-2.75s; not pristine production quality.
  Decoded original/muxed audio correlation0.767, best lag41.5ms (one
  frame, consistent with the initial portrait frame). This is soundtrack
  alignment evidence and manual visual QC, not a validated objective
  phoneme/lip-sync or identity score.
- GPU container start to app stop observed 325s, not billed seconds.
  At Modal rates GPU estimated $0.676; requested CPU8 cores $0.034 and RAM
  128GiB $0.092, combined ~$0.803, excluding CPU prep/storage; actual bill
  unknown. All five owned apps stopped/tasks0, no owned containers.

### Alternative DiffSynth-Studio Avatar Pro candidate

[DiffSynth comparison and reproducible acceptance commands](DIFFSYNTH.md):
separately pinned single-GPU-native W4A8 packaging; successful B200 retest
produced the same 3s/73-frame fixture with about half the sampled VRAM
(82494MiB vs164182MiB SGLang) and shorter cold function (220.870s vs310.318s).
Generation was slower and later artifacts more severe on the face/body.
Keep SGLang as the present visual reference; do not treat successful output
validation as visual quality acceptance or change default deployment.
