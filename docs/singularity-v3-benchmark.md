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

## Real Tela acceptance: 2026-12-27 (Asia/Southeast)

Both full immutable artifacts were downloaded and SHA-256 verified on CPU, then
rendered once on an RTX PRO 6000 Blackwell Server Edition, Tela v0.5.26.
Same fixture SHA-256 `051a3a4e6a38c8e5c054c972abac653f95199bb0d77c94279ea14fa23719aecd`,
same prompt/seed42, 50 Euler updates, shift12/3, CFG1, dense attention and no LoRA.
Both outputs were 864×480, 124 frames at 24 fps (5.167 s), stereo 32 kHz audio.
No retries. These are two single-run measurements, not a statistical benchmark.

| Measured stage | Full INT8 | Full BF16 |
| --- | ---: | ---: |
| Checkpoint bytes | 34,004,507,622 | 66,280,502,560 |
| Encoder (native log), s | 15.79 | 17.32 |
| DiT (native log), s | 90.49 | 132.74 |
| VAE (native log), s | 1.97 | 2.04 |
| Native render total, s | 112.12 | 156.14 |
| CLI wall (cold-inclusive), s | 134.82 | 157.99 |
| Render receipt total, s | 134.97 | 158.15 |
| GPU worker before commit, s | 158.92 | 207.40 |
| Sampled peak GPU memory, MiB | 25,727 | 44,127 |
| Native DiT resident weights, GiB | 19.6 | 37.5 |
| Output bytes | 1,526,293 | 1,465,463 |

INT8 output SHA-256: `a518c7bbd770b5ec1c79ae7667ba624146747d15de650ee9738b6c5ba76b7cd5`.
BF16 output SHA-256: `f5c0b26f049b88c1645b3e0f36e65693da3a599f2f4d873070498d12232262ab`.
Both downloaded hashes matched receipts. BF16 checkpoint SHA-256:
`e518adb99f77b51317bc97a39c96f521b270d873712c0c060bc7e423a03466fa`.

Both logs confirm all 50 DiT blocks resident and CUDA Graph enabled; Tela synthesized
rank-8 AdaLN for both unpruned checkpoints. INT8 native denoising was approximately
1.47× as fast; INT8 saved ~41.7% sampled peak memory. This is a model/engine precision
comparison, not exact dense unpruned arithmetic or a claim of quality equivalence.
Cold asset checks and CPU preparation time differ and are not included in native
render totals. No quality ranking is inferred from one fixture.

SGLang first GPU startup failed on local model directory layout. The corrected
native directory view passed a real CPU-only installed-engine registry/format
preflight, recognizing 250 INT8 markers; no second GPU generation was requested.
The user chose Tela only for further tests. vLLM-Omni remains not tested for V3
serialized INT8. No permanent benchmark deployment remains active.

## BF16 warm-server repeat: 2026-12-27

Same exact V3 BF16 artifact, reference, 50 Euler steps, seed 42, 864×480×124 frames,
CFG1, shifts 12/3, original BF16 text encoder, FP16 dense attention, FP16 video
VAE and no LoRA, sparse attention or step cache. Tela v0.5.26 on one RTX PRO 6000.
The CPU verified the checkpoint once before GPU; the warm worker rechecked its
pinned manifest identity, byte count and mtime. Modal RAM request was 48 GiB,
4 CPU cores, no explicit RAM cap. The native service retained the encoder and
VAEs in host-pinned memory across two sequential identical requests.

| Observed stage | Original one-shot BF16 | Serve request 1 | Serve request 2 |
| --- | ---: | ---: | ---: |
| Native conditioning encode, s | 17.32 | 1.746 | 0.0053 |
| Native DiT, s | 132.74 | 133.035 | 133.679 |
| Native video decode, s | 2.04 | 2.248 | 2.157 |
| Native render total, s | 156.14 | 137.07 | 135.88 |
| HTTP request wall seconds | N/A | 138.43 | 136.94 |
| Sampled GPU peak, MiB | 44,127 | 44,247 | 44,247 |

Server readiness took 69.11 s (including preload), CPU preparation 64.86 s,
GPU worker elapsed before commit 347.32 s for both requests, remote wall
375.66 s. Asset mount verification on GPU 1.41 s. Do not compare startup-inclusive
cold time to hot request time as if they were identical boundaries. CPU cgroup
current memory after request 2 was 72,090,501,120 bytes (~67.14 GiB), and
Tela's host-resident auxiliaries measured 69,056,142,848 bytes (~64.31 GiB).
The observed cgroup limit was 1 TiB, not a guaranteed allocation or a physical
host-RAM measurement; CPU peak counter was unavailable. No auxiliary eviction,
spill or DiT heap park. Both DiT graphs remained enabled (50/50 blocks resident).
Prompt/reference encoding cache hit only on repeated identical request.

Both warm MP4 files were exactly 1,310,582 bytes and had identical SHA-256
`f5b8157abac06265093605671e6b9adfdd848c30b8a118812578ecdb5f329b3b`.
Independent FFmpeg decoding confirmed identical yuv420p frame stream SHA-256
`d3c283f7c98412e3fe15787809a95a63082eb6000e45a98f8882d1156ab7bf53`
and f32le PCM SHA-256
`8851fc2fa6c93d509cc146c529175ed9d5ebe68f8fd4732c9e4bbbf3f1a4d505`.
Identical seed, 124 frames, stereo 32kHz, 330,666 scalar audio samples.

**Boundary:** the earlier one-shot BF16 output was NOT bitwise equal to either
server output: decoded frame PSNR 17.164438 dB / SSIM 0.547118, audio RMSE
0.00709638 and cosine 0.423087. These are similarity metrics, not a perceptual
quality score. The logs show host-pinned versus mmap encoder, and overlapped
conditioning in serve mode; these are differing execution paths, not proof of
the exact cause of divergent trajectories. Do not claim lossless equivalence
between CLI and serve. The exact repeat proves cache reuse within serve for this
fixture. Additional controlled tests are needed before any production
equivalence claim. The ephemeral GPU app stopped with zero tasks after the two
renders; no persistent service or extra GPU run was started.

### Confirmed input normalization mismatch

A post-run PC2 audit compared the prior CLI video's embedded prompt with the actual
Windows fixture file: raw file 574 UTF-8 bytes, five CRLF line endings; CLI
embedded prompt 569 characters with LF. Applying the pinned Tela
`normalize_prompt_file_bytes` semantics produced exactly the embedded original
prompt (SHA-256
`970be677ce9d258a940b95ba70f7d7a838b9838ec73ede89d093c8c2b1280b7d`).
The warm HTTP path had passed the raw string as-is instead. This is a confirmed
input mismatch, so the CLI-versus-serve similarity scores above are not a
controlled precision/parity comparison. Normalize only the warm HTTP prompt to
the CLI file interpretation, including BOM/newline/trailing-whitespace handling,
and record its effective SHA in future receipts. The two warm results remain
valid evidence of identical-prompt cache reproducibility. A further true GPU
replay with the corrected prompt would be needed to isolate remaining runtime
differences; no additional GPU run was started.

Cold and warm Tela benchmark receipts now require the same observed media contract before publishing the output: 864×480, 124 frames at 24 fps, and stereo 32 kHz audio. Both record the hash of the effective normalized UTF-8 prompt. These checks scope only to this fixed benchmark, not ordinary generation or editing.
