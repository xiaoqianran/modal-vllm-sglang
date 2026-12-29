# Ming-Image-0.2-Design-Layer (SGLang)

A separate private SDK candidate in image family 003, with its own checkpoint and
Modal App `008-ming-image-design-layer`. This does not change the `image-003`
default Design selector or expose decomposition through the single-image gateway.

- Weights: `inclusionAI/Ming-Image-0.2-Design-Layer` at
  `8cee63bf56703672f8a3a3b0a92fb34b9424d1ec`. The shared CPU downloader verifies
  all 7 MLLM, 2 connector and 9 DiT shards plus MLP/VAE/configs.
- Self-built Debian Slim/Python 3.12, uv, SGLang **1.0.1**, Torch **2.15.0+cu134**,
  Diffusers **0.37.0**. Linux/amd64 hash lock uses wheel-only dependencies, including official FlashInfer 0.7.7 SM120f/cu134 provider (~249 MB) and cubin (~1.84 GB), pinned using upstream release SHA256.
  Install the AOT discovery shim separately with hashed, wheel-only, no-deps installation. Use the explicit official PyTorch cu134 index because the build-time uv backend alias may lag.
  No silent source builds; missing specialized modules may still require JIT.
  Modal caches image layers; runtime executable-cache directories isolate exact
  recipe, checkpoint, GPU/driver and CPU identity. No reuse without full identity.
- One **RTX PRO 6000 96GB** by default, official 1024 working resolution, 2 layers,
  native BF16 residency, 12 steps, model-native CFG 2, no VAE tiling,
  Snapshot, approximate caching or quantization. SGLang upstream verified H200
  for this checkpoint. PRO6000 passed real two-layer 512px acceptance on 2026-12-29; 1024 is the quality candidate pending hardware validation. L40S 48GB cannot
  hold the complete BF16 weights (65,177,467,968 bytes; 60.701 GiB); encoder/DiT offload needs a separate test
  and may add transfer overhead.
- Author also supplies native PyTorch inference. No matched same-checkpoint,
  same-GPU comparison proves which of native, SGLang and vLLM-Omni is fastest.

From repository root:

```bash
# Free local download plan
uv run python models/image-003-ming-image-design-layer-sglang/download_model.py
# Approved CPU download
uv run python models/image-003-ming-image-design-layer-sglang/download_model.py --execute
# Approved private deploy; scales to zero after 15 seconds
uv run modal deploy models/image-003-ming-image-design-layer-sglang/app.py
# Validate input locally, no remote call
uv run python models/image-003-ming-image-design-layer-sglang/infer.py input.png out --layers 2
# Approved GPU call; retrieve every RGBA layer and manifest
uv run python models/image-003-ming-image-design-layer-sglang/infer.py input.png out --layers 2 --resolution 1024 --execute
```

The 1024 bucket is the model-author default, not a mandatory square canvas.
Non-square references select the closest native SGLang aspect bucket and restore
the reference ratio. Inputs outside 1:4–4:1 fail before GPU.
512 is an explicit fast option.

Pass a per-layer specification with `--prompt` (including front-to-back
character rigging prompts). Explicit layer count must match any prompt
`Number of layers: N` or `into N layers`. Service speaks the upstream multipart
`/v1/images/edits` API on container loopback only. All ordered RGBA PNGs are
kept as `layer_01.png` etc.; exact byte count, dimensions and SHA256 recorded,
and no composite layer inserted. The receipt includes sampled peak GPU usage, host RAM, container identity, startup and inference timing. Output manifest committed last; no overwrite.

The wheel image and 512 GPU path were verified on 2026-12-29. The private SDK App is deployed with zero minimum containers. See [acceptance and regression record](../../docs/ming-image-acceptance.md).
References: [SGLang 1.0.1 cookbook](https://github.com/sgl-project/sglang/blob/v1.0.1/docs/cookbook/diffusion/inclusionAI/Ming-Image.mdx),
[upstream HTTP tests](https://github.com/sgl-project/sglang/blob/v1.0.1/python/sglang/multimodal_gen/test/server/test_server_ming_image.py),
[author implementation](https://github.com/inclusionAI/Ming-Image),
[FlashInfer release](https://github.com/flashinfer-ai/flashinfer/releases/tag/v0.7.7).
