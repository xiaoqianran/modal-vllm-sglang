# 022 Muse Glimmer 1.5 30B · Basalt

The first implementation reuses the 023 native LLM runtime, authentication and CPU downloader. The temporary single-GPU acceptance below passed on 2026-12-28. Persistent public deployment remains untested. The current v0.12.0 release recipe uses the signed manifest and pinned Linux x64 archive; the historical GPU results below are v0.11.0, and v0.12.0 GPU acceptance is pending.

- Upstream engine: [Basalt v0.12.0](https://github.com/jesdga95/basalt/blob/v0.12.0/docs/models/museglimmer.md), verified release archive SHA-256 in model.json; no source build or engine OCI import.
- Public pack: [Muse-Glimmer-1.5-30B-NVFP4.basalt](https://huggingface.co/jesdga/Muse-Glimmer-1.5-Basalt), revision `cc9927ff66a17699b784c3840ca2537e61a841d3`, 19,307,681,408 bytes (17.98 GiB); upstream LFS SHA-256 `81e22de281e86879333edc91f5a0b1c9e0bbd98c58f9a6da013921260cab385e`. This is the Basalt maintainer's pack of Meta's NVFP4 release, with vision and DFlash 2 drafter; not a newly quantized BF16 pack.
- RTX PRO 6000, 1,048,576 max context, INT8 KV, four active request slots sharing the pool, DFlash 2 spec 16, dynamic vision, 300s idle scale-down. This is a configured limit, not evidence four full-context requests fit simultaneously. Engine documentation supports text/image/video input and text output.
- Provider's 600 W PRO 6000 single-request benchmark (not a Modal measurement): with DFlash 2, conversation 292, structured output 1128, prose 235 tokens/s; without drafter 99/97/99. Test ordinary text, images, streaming/tool calls and actual memory before relying on the speed.
- Reasoning effort supports low/medium/high/xhigh; Basalt maps none/minimal to low for this model. Choose per request.
- API authentication reuses the existing `qwen4-shared-api-key` Modal Secret (LLM_API_KEY) without putting credentials into Git. If absent on the selected account, create it before deployment.

Local plans do not allocate GPU:

```powershell
uv run python run.py inspect 022
uv run python run.py download 022
uv run python run.py deploy 022 --dry-run
```

After explicitly approving cloud preparation and a GPU test:

```powershell
uv run python run.py download 022 --execute
uv run python run.py deploy 022
```

The API model alias is `muse-glimmer-1.5-30b`; use a Bearer token. 023 remains unchanged.


## Modal single-GPU acceptance (2026-12-28)

Source commit `fcd5f20`; temporary App `ap-eNmAGovhL629FswDjuEGAT`, GPU call
`fc-01MAX4SABK6SHWDNFAQYQ4J5QD`. Real RTX PRO 6000 Blackwell Server
Edition (97,887 MiB, driver 620.70.10). Basalt v0.11.0, actual NVFP4 pack
with DFlash 2 (16), INT8 KV, four slots and 1M configured context.

- CPU HF download: 19,307,681,408 bytes / 50.588 s (~381.7 MB/s).
- CPU preflight: complete upstream SHA-256 matched, inventory fingerprint
  `5ad5ea4ed47a2d50436286565c845dd4d338eb90d317598ef17d8c0cc85029fa`;
  28.499 s, actual uv 0.13.6.
- Engine process to model health: 27.114 s; GPU function 30.048 s.
  Peak sampled GPU memory: 20,491 MiB (57 samples at approximately 0.5 s).
- Native API auth: correct key 200, missing/incorrect 401. Ephemeral test key
  only, no public endpoint and no production secret verification.
- `/v1/models` reported 1,048,576 context, one GPU, INT8 KV, 4 slots, text/image/video
  input and text output, default reasoning effort xhigh. Requests below explicitly
  used low effort and temperature 0. No 1M-context, simultaneous four-request,
  video or public-endpoint test was performed.

| Real request | Completion tokens | Engine log tok/s | Client timing | Check |
|---|---:|---:|---|---|
| Explain why the sky is blue | 207 | 396.1 | TTFT 0.131s, 0.632s total, streamed estimate 423.61 tok/s | completed; 122 reasoning tokens |
| Integers 1–100 | 256 | 837.7 | TTFT 0.060s, 0.344s total, streamed estimate 898.36 tok/s | token cap truncated after 71; speed sample only |
| Synthetic 224px blue square | 68 | 206.0 | 0.462s total | correct color, HTTP 200 |
| Required get_temperature(city=Tokyo) tool call | 68 | 472.4 | 0.193s total | exact function and city, HTTP 200 |

Engine log generation rate and streaming-client estimate use different timing
boundaries; both count reasoning tokens where present. Draft acceptance
32% / 86% / 24% / 51% respectively. These are four short requests, not a
statistical benchmark nor a claim of sustained 1000 tok/s.

First local CLI attempt failed on Windows GBK before registering functions;
the second failed CPU-only harness module resolution. Fixed UTF-8 and explicit
worker/config mounting. Both failed Apps were stopped and had no GPU execution;
only the third attempt ran a single GPU. Download, publish and GPU acceptance
Apps are stopped; their container lists and the account container list were
empty after the run. The existing 009 deployment was not touched.
