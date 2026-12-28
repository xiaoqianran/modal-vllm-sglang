# 022 Muse Glimmer 1.5 30B · Basalt

The first implementation reuses the 023 native LLM runtime, authentication and CPU downloader. It is a deployment candidate: offline configuration tests do not establish GPU startup, quality or speed.

- Upstream engine: [Basalt v0.11.0](https://github.com/jesdga95/basalt/blob/v0.11.0/docs/models/museglimmer.md), verified release archive SHA-256 in model.json; no source build or engine OCI import.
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
