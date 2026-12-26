# Singularity V3 — full INT8 backend comparison

## Boundary and architecture

One pinned model asset, one reproducible comparison input, separately pinned engine runtimes.

```text
                    benchmark manifest / existing task format
                                    |
                    shared CPU preparation + model-store V2
                                    |
                 +------------------+-------------------+
                 |                  |                   |
         SGLang Diffusion        Tela native        vLLM-Omni
         H3 weight override      H3 checkpoint       blocked: loader
                 |                  |
                 +------------------+
                                    |
                  MP4 + actual per-stage metrics + receipts
```

The production runner currently supports Pika's T2VA/FL2VA keyframe transport, not arbitrary Ref2VA references.
The comparison uses explicit opt-in paths; existing Pika, H3 Image and Tela defaults remain unchanged.
The pinned artifact is the 34,004,507,622 byte full INT8 V3 checkpoint, not the pruned checkpoint or a runtime quantization of BF16.

## Reproduce the local input (no cloud calls)

```sh
python tools/singularity_v3_benchmark.py outputs/singularity-v3-int8
```

Uses an original deterministic RGB PNG and structured Ref2VA prompt with environmental sound only.
Keep the requested 864×480, 5 seconds (124 frames target), 24 fps, seed 42, Euler 50 denoise updates,
video shift 12, audio shift 3, CFG 1 and no LoRA or step-cache. Record actual frame count, quantization,
component formats, kernel approximations and sampling schedules; comparisons with different effective contracts
are not exact-arithmetic comparisons. Record GPU allocation, cold/weights/denoise/VAE/generation time,
peak VRAM, output dimensions/frames/audio and output SHA256. Do not invent missing metrics or rank
quality from one example. The fixture is a smoke test, not a representative dataset.

## Upstream compatibility

- [SGLang H3 cookbook](https://github.com/sgl-project/sglang/blob/main/docs/cookbook/diffusion/MiniMax/MiniMax-H3.mdx)
  documents hybrid DiT loading and previous Singularity INT8 weights. V3 exact compatibility requires actual load and generation.
- [Tela CLI](https://github.com/sfumato-ai/tela/blob/main/docs/cli.md) accepts a separate H3 safetensors checkpoint.
  Its full H3 loader may synthesize a rank-8 AdaLN approximation; report this separately even when checkpoint bytes match.
- [vLLM-Omni 0.34.0 ConvRot](https://github.com/vllm-project/vllm-omni/blob/06a28821a7f72bdb436c3df656b10f67fded0846/docs/user_guide/quantization/convrot.md)
  documents online weight quantization rather than loading serialized ConvRot checkpoints. The V3 header contains
  250 I8 matrices, associated F32 row scales and U8 Comfy metadata tensors. The header alone does not prove
  exact rotation format. Native H3 loading expects a specific partition/component structure; simply renaming
  keys or invoking online quantization does not preserve this artifact. The
  [newer QAT override](https://github.com/vllm-project/vllm-omni/blob/99214dfcfe1a280762f4753ac4cfaa8d80b43e79/vllm_omni/diffusion/models/minimax_h3/qat.py)
  requires a different checkpoint/config/sampling contract. A future serialized loader needs verified
  format metadata, code/scale/rotation preservation, QKV/GEGLU mapping and CUDA parity. Do not register this backend
  until it is supported.

## Execution safeguards

Weights and derivative terms: [V3 model card](https://huggingface.co/DataifyResearch/Minimax-h3_Singularity_V3),
[H3 license](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE).
Use only an eligible region/authorization. CPU prepares and verifies the pinned artifact before GPU starts.
Select one GPU and an explicit eligible compute region; no persistent deployment, automatic retries, or
implicit fallback. A failure is a result, not grounds to substitute different model weights.
