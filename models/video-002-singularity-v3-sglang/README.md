# Singularity V3 full INT8 — SGLang candidate

**Experimental candidate, no production registration.** The model is not yet
known to load or generate successfully on one GPU. Existing Pika jobs and
deployments are unchanged.

## Pinned sources

- [Singularity V3](https://huggingface.co/DataifyResearch/Minimax-h3_Singularity_V3/tree/6a071b1cab44c5ace5b611644673683005d42653):
  `Minimax-h3_Singularity_ref2va_v3_int8.safetensors` (34,004,507,622 bytes; SHA256
  `ad57a3e799d568194193c5035a0f947140b2630f0ed9125465d0b95338527c48`).
  Not the pruned 21 GB edition.
- [Official MiniMax-H3 base](https://huggingface.co/MiniMaxAI/MiniMax-H3/tree/12253298adb81e36757eabebb81d2ba1c0cc70cc):
  native Ref2VA model config, BF16 text encoder, FP32 VAEs, processor, tokenizer.
  The replaced 66 GB base transformer shards are excluded.
- [SGLang nightly 2026-12-07 (2d0875fb4a)](https://github.com/sgl-project/sglang/tree/2d0875fb4a):
  the same pinned wheel and CUDA 13.0 dependency lock already used by Pika.
  The [pinned upstream guide](https://github.com/sgl-project/sglang/blob/2d0875fb4a/docs/cookbook/diffusion/MiniMax/MiniMax-H3.mdx#singularity-hybrid-weights)
  documents direct hybrid full/pruned INT8 **V1.3**, not V3. The source maps
  `--model-variant hybrid` to Ref2VA and requires explicit transformer override.
  The image has an isolated pinned, SHA256-checked comfy-kitchen 0.2.45 wheel.

The real Hugging Face SDK metadata check returned both repositories as public,
not gated (`token=False`), and selected 70 base files (77,770,681,829 bytes) plus
three Singularity files (34,004,525,347 bytes). This checks metadata only; not
successful weight transfer or GPU inference.

## Operation boundary

`model.candidate.json` is deliberately not `model.json`; standard discovery
must not advertise a new, unverified production service. The generic task
gateway only transports FL2VA keyframes today. This benchmark uses the actual
native SGLang video async API with a server-local semantic Ref2VA image via
the existing SGLangVideoClient. No local wrapper pretends Ref2VA is FL2VA.

The dedicated benchmark process reuses the common Modal runtime image factory,
cache manifest checks, shared Volume V2, CLI command substitution, video API,
resource sampling and verified result collection. CPU prep is a separate app,
so GPU inference is never started by preparation. There is one GPU, no retries,
a 1,200-second timeout, and the subprocess is reaped even if an error occurs.
Both apps request the explicit eligible `ap-southeast` region, not an automatic
worldwide fallback. Users must satisfy the MiniMax H3 Community License and
applicable territory restrictions before weight preparation or usage.

## Actual opt-in

First inspect the free download plan:

```bash
python tools/download_models.py models/video-002-singularity-v3-sglang/model.candidate.json
```

Then, only with explicitly authorized compute/storage and compatible territory,
run the **CPU-only** preparation app. It verifies each file against pinned Hub
metadata; existing verified shared files are reused and any corrupt existing
file fails closed. Only the coordinated shared-cache writer should run at once.

```bash
SINGULARITY_REGION=ap-southeast uv run modal run models/video-002-singularity-v3-sglang/prepare.py --prepare-only --execute
```

The physical Volume path under the common /inference mount is
`/inference/shared-hf/DataifyResearch/Minimax-h3_Singularity_V3/6a071b1cab44c5ace5b611644673683005d42653/model/Minimax-h3_Singularity_ref2va_v3_int8.safetensors`.
Other backends can reuse this same path rather than downloading another 34 GB.
The verifier checks file digests before publishing the existing runtime cache
manifest. Keep this shared revision immutable throughout the comparison.

After CPU prep, explicit one-shot GPU command (the shared fixture is produced
by the comparison coordinator):

```bash
SINGULARITY_REGION=ap-southeast uv run modal run models/video-002-singularity-v3-sglang/app.py \
  --reference /path/to/reference.png --prompt-file /path/to/prompt.txt \
  --output /path/to/results/sglang --run-id sv3-sglang-r01 --execute
```

The candidate uses 50 Euler denoise updates, video/audio flow shifts 12/3,
the H3 default distilled CFG=1, seed 42, 480 short edge 16:9, 5 seconds,
no adapters and lossless quality. Source reference resize mode `max` and exact
FA attention are explicit. The GPU candidate verifies full INT8 SHA256 again,
then records hash-check duration separately (this may warm storage and is not
a pristine cold-cache benchmark), cold engine ready, submit-to-completion, and
download timing. Actual video dimensions, codecs/frame count/audio stream,
and sampled GPU peak are recorded. Do not infer missing per-stage timings.

## Verified offline only

```bash
python -m unittest discover -s tests -p test_singularity_v3_sglang_candidate.py -v
```

### Native local-cache layout regression (2026-12-27)

The first GPU candidate stopped at model registry validation before loading
the transformer. The official HF root contains a modular model index, whose
component entries are triples. The pinned SGLang local registry's generic
filesystem validator instead expects two-element native component declarations
or root-level transformer/vae. A model path with only the actual `Ref2VA/`
partition fails before SGLang applies the semantic hybrid variant.

The candidate now constructs an ephemeral directory with the exact native
Ref2VA model index at both root and `Ref2VA/`, symlinks the existing prepared
non-DiT component directories, and copies only transformer config metadata.
SGLang resolves the native model explicitly and still selects its `hybrid`
variant plus the exact full INT8 override. The shared cache is not changed.

The exact pinned upstream validator reproduced the original failure on
official metadata with fixture directories, and succeeded after this local
view was applied at both root and actual hybrid-selected Ref2VA. A seventh
regression test verifies metadata isolation and symlinks. This is not GPU
acceptance.

Optional, only after cache prep, run the cached CPU probe using the same
engine image (zero GPU, no weight redownload, max 180 seconds):

```bash
SINGULARITY_REGION=ap-southeast uv run modal run models/video-002-singularity-v3-sglang/preflight.py --execute
```

It reads the installed wheel's exact filesystem validator and hybrid mapper,
validates the actual verified cache's local view, and attempts direct native
registry and quantization-marker inspection. CPU-incompatible imports or
failed probes are recorded as not verified; they are not successful inference.
