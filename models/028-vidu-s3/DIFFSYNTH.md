# DiffSynth-Studio comparison candidate (028)

Native [Vidu-S3 docs](https://diffsynth-studio-doc.readthedocs.io/en/latest/Model_Details/Vidu-S3.html)
and [official W4A8 Avatar example](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/vidu_s3/model_inference/Vidu-S3-Pro-W4A8-Avatar.py).
No production deployment or default change. **Experimental candidate: GPU
acceptance failed before generation; the scoped text-encoder fix is CPU
validated, not yet GPU-validated. No comparison video exists.**

DiffSynth 2.2.5, pinned source `7e0e5171c47404a6d1fc26f994253f7bd1adf2f3`.
Debian Slim + precompiled cu130 Torch2.14 and Triton3.8, transformer5.22.2,
PyAV19.0.2. Upstream Python source built as a wheel from the pinned commit; native
dependencies installed precompiled. B200 SM100 is not supported by the upstream SageAttention 8-bit
backend (its implementation falls back to PyTorch SDPA); use the official
registered `torch` SDPA path explicitly for the DiT. The separate T5Gemma
text encoder needs `eager` for softcapped attention, as detailed below.

## Why one additional weight download is necessary

The official docs identify the Pro release as TP4-sharded and the DiffSynth
repackage as single-GPU-native. CPU hash verification of the existing HF
Avatar-Pro W4A8 backbone returned structural ID
`4dbc110af91c75962db556b41c01ec6b`; DiffSynth's native registered W4A8 Pro
expects `e66d5d697e828395c40026252a3b8c2c`. Do not assume the original
weights are loader-compatible. No upstream verified conversion utility
was identified; no manual tensor concatenation is attempted.

The public official ModelScope repackage is pinned to revision
`96d736a9bb41066bd5309e9217284fc3212f610b`. Eleven files (84,307,175,632B)
each have expected size and SHA256 in `diffsynth-repackage.json`.
All six other components reuse the already-verified Avatar/Editing caches.
No repeat T5, refiner, LightVAE, audio VAE, wav2vec or Wan VAE downloads.

## CPU preparation and single-GPU candidate

```bash
python models/028-vidu-s3/diffsynth_prepare.py --profile YOUR_PROFILE --workspace YOUR_WORKSPACE --run-id prepare-v1 --workers 3 --download-budget 3600 --min-rate 16384 --execute
python models/028-vidu-s3/diffsynth_acceptance.py --phase environment --run-id env-v1 --profile YOUR_PROFILE --workspace YOUR_WORKSPACE --output ./diffsynth-run/environment.json --execute
python models/028-vidu-s3/diffsynth_acceptance.py --phase preflight --run-id preflight-v1 --profile YOUR_PROFILE --workspace YOUR_WORKSPACE --portrait portrait.png --speech speech.wav --output ./diffsynth-run/preflight.json --execute
# Only after all eleven weights and seven structural hashes pass, with explicit GPU budget approval:
python models/028-vidu-s3/diffsynth_acceptance.py --phase gpu --run-id gpu-v1 --profile YOUR_PROFILE --workspace YOUR_WORKSPACE --portrait portrait.png --speech speech.wav --preflight ./diffsynth-run/preflight.json --output ./diffsynth-run/receipt.json --execute
```

The candidate requests one B200, no GPU fallback, one call, zero retries,
no persistent deployment, 1500s execution and 300s startup. The fixed
acceptance fixture is the same 3s PCM16 driving audio, 576x768 portrait,
two caption intervals and seed42 as the SGLang Avatar Pro test.
DiffSynth uses the native single-GPU W4A8 repack and CPU offload/prefetch;
target backbone448x592 and 2x refiner output896x1184, 73 frames. This is
an end-to-end workflow comparison, not an identical-packed-weights or
identical-RNG kernel experiment.

### Bounded persistent CPU downloads

The 0.7.3 official ModelScope Hub SDK manages range requests, content-range
checks, retries and final SHA validation. The revision-scoped
`.sdk-staging` directory in the shared Volume preserves native
`<file>_<start>_<end>` parts between sequential runs. Keep same SDK,
part size160MiB, revision and expected SHA. A failed SDK call joins its
range workers before the wrapper commits the stable partials. Only complete
official SHA-verified files are moved to the immutable final path; only
after all eleven shard receipts are complete is the ready marker published.
No manual range stitching, no concurrent writers of the same shard, no
automatic relaunch. An abrupt container loss can lose the latest uncommitted
bytes; final integrity check protects against incorrect publication.

3600s per-file budget, 3900s Function deadline, three CPU containers with
eight range streams each, 16KiB/s minimum read rate, bounded SDK retries.
This addresses observed 46.9KiB/s slow ranges without unbounded retry.
Upper requested CPU+2GiB RAM charge for three 3900s containers is about
$0.205 at published Modal Functions rates; setup, rehash, storage and
actual billing are separate.

## Measured CPU evidence

- Native image: apt37.91s; uv wheel layer50.33s (82 package preparation
  10.68s, install3.33s, bytecode6.90s); env2.00s. Actual import gate passed
  (app `ap-DZ8Jf7wem2sZcYtD89a8Na`, call `fc-01MAW5TDHCPSAECRJHFM21AHXV`).
- Common-only CPU gate pass (app `ap-hnGkCQmjbaKBFkVXwQs4d4`, call
  `fc-01MAW6V9K5V23B6FE2XV5MXTDB`) checked the installed git source
  provenance and all six common structural IDs against the DiffSynth
  registry. The original backbone structural mismatch above is measured,
  not guessed. Input digests match the prior SGLang Avatar fixture.
  Common-only receipt cannot authorize GPU.
- Initial CPU registration failed before transfer (remote module import path).
  Fixed; first actual direct-stream attempt verified seven shards, then
  stopped after persistent rate shortage. SDK ranged attempt verified
  eighth shard in119.658s, remaining three repeatedly hit
  `_DownloadTooSlowError`. AP-southeast CPU attempt also failed:
  range167772160-335544319 of shard5 received46,867B/s below131,072B/s
  for60s, exhausted retries. All these owned apps stopped before the
  next attempt. Eight completed shards59,327,157,632B; three outstanding
  shards #3/#5/#7 total24,980,018,000B. No repeated original HF weights.
- Persistent range staging is the subsequent explicitly authorized
  constrained continuation; prior ephemeral SDK chunks are not safely
  recoverable after their workers stopped.


## Final weight publication and GPU acceptance (2026-12-28)

All eleven files, 84,307,175,632B, are now verified and retained. The
persistent-range continuation (app `ap-pr5gSJQPW52VBeCnkPayh1`) reused eight
SHA-validated files, then completed #7 in 105.247s, #3 in 530.110s and #5
in 1241.961s; map plus publication took 1622.641s. No duplicate original
common model download. A separate CPU preflight app
`ap-MTNbTc3Va8mEKVl8cmFplW` verified all seven structural IDs, exact fixture
and combined fingerprint
`c783c74b4b9276c0fa9bbcbf777d9ee070cca4cbfe3d0a124ada51ebac7d429f`.
That original preflight did not instantiate the text encoder.

One actual B200 attempt app `ap-1UMwE20kiqUkPOVtiIlqTS`, call
`fc-01MAW8W7FV79RRXDQ29DFZ9KAC`, initialized the native W4A8 backbone
(345 quantized linear replacements), refiner, LightVAE and audio VAE.
It failed while constructing the T5Gemma encoder, before any inference.
Remote wall 55.908s, sampled peak 1164MiB (46 samples, not a successful
inference peak), B200 183359MiB driver620.70.10. Observed GPU container
lifetime upper span72s, GPU-only estimate about $0.150, not a billing
receipt. Requested CPU/RAM extra and actual charges are separate. No video,
no throughput or quality comparison, no GPU retry. All owned GPU/CPU apps
stopped and their container lists empty.

### Scoped upstream compatibility fix

Transformers 5.22.2 explicitly declares T5Gemma's `_supports_sdpa=False`
because standard SDPA does not implement its attention-logit softcapping;
DiffSynth's pinned source incorrectly selects SDPA in
`diffsynth/models/vidu_s3_text_encoder.py`. The native constructor accepts
only the config argument. Its config setter propagates the chosen
attention implementation to nested subconfigs. The original GPU error was
`T5GemmaEncoderModel does not support ... scaled_dot_product_attention`.

At image build time, assert the exact pinned upstream commit and replace
only that module's explicit SDPA selection with eager. The first CPU patch
attempt (`ap-AUoOOTeRTxxLWIkjO9siwd`) still ran stale uv-precompiled
bytecode despite the patched source. The final patch removes only that
module's cached pyc, not unrelated dependencies. It does not modify
Transformers globally, the W4A8 backbone, or the DiT torch backend.

Actual CPU environment acceptance passed app `ap-qgOJ7VtdSYCLDLk85ZiRHk`,
call `fc-01MAW974NPQMCP49G1SV6V8PE5`: imported wrapper bytecode selects
eager, full 42-layer wrapper meta constructor succeeds, top-level and
nested encoder configs both eager, explicit SDPA negative control reliably
fails, and a tiny two-layer T5Gemma eager CPU forward returns finite
1x3x64 activations with the same Transformers/torch package versions.
13 offline targeted tests passed, including stale bytecode cleanup and
SDK resume/publish behavior. The GPU gate now demands the eager preflight;
a future explicitly approved single-B200 test must first run the updated
CPU weight/media preflight on this patched image. This is CPU validation
of the constructor and attention path only, not a successful GPU result.
