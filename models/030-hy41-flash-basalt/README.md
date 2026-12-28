# 030 Hy4.1-flash · Basalt

Native Blackwell text inference using the project's existing LLM serving,
authentication and CPU downloader. No public deployment was performed by this
one-shot acceptance.

- Public maintainer pack [jesdga/Hy4.1-flash-Basalt](https://huggingface.co/jesdga/Hy4.1-flash-Basalt),
  revision `1386b3f246767544392aa8f3c6ee0312dfd8689a`, `Hy4.1-flash-NVFP4.basalt`,
  158,758,767,345 bytes, SHA-256 `42674d2f959a6d58eefc5b0c3e20f8ebad08a1a5c901623c761bf328befe44eb`.
  Built from the standard Tencent BF16 revision `e08355106a4203e212bc512c809912a28d2509ff`,
  not the modified benchmark pack and not a Tencent-official quantized release.
  Follow the original Tencent Hy License terms.
- Basalt source [45e8a619](https://github.com/jesdga95/basalt/tree/45e8a619fe1e4af994dc02286d91049dcde74857):
  CPU precompile only Hy4 architecture on sm_120, pinned CUDA 13.4.3 devel
  base image (amd64 OCI digest), Ubuntu 24.04, GCC 13, Python 3.12, upstream
  pinned uv lock and latest installed uv. No prebuilt Basalt OCI image and no
  GPU compilation.
- Initial bounded operating point: one RTX PRO 6000, 8 CPU, 128 GiB host RAM,
  FP16 KV, one request slot, 8192 context, DFly2.1 spec 8 with suffix drafting
  disabled, `--ple-io ram` for Engram table, text-only `--vision off`.
  The pack also includes the vision tower; vision, longer context, concurrency
  and alternate hardware have not been accepted.
- DFly2.1's target verifies drafts; the plain NVFP4 pack has not been assumed
  equivalent to the modified 96GB demonstration. Actual expert residence and
  decode rates must be read from the real GPU acceptance.

## Commands

Local planning uses no GPU:

```powershell
uv run python run.py inspect 030
uv run python run.py download 030
uv run python run.py deploy 030 --dry-run
```

Only after authorizing the corresponding resource use, on the intended Modal
profile and environment:

```powershell
uv run python run.py download 030 --execute
uv run modal run models/030-hy41-flash-basalt/acceptance.py --stage build --receipt build-receipt.json
uv run modal run models/030-hy41-flash-basalt/cache_preflight.py --receipt cache-receipt.json
uv run modal run models/030-hy41-flash-basalt/acceptance.py --stage preflight --cache-receipt cache-receipt.json --receipt cpu-receipt.json
uv run modal run models/030-hy41-flash-basalt/acceptance.py --stage gpu --receipt cpu-receipt.json
```

The last command performs one short private acceptance (600s maximum function
time, no retries). It is not a service deploy. The build/weight SHA can run in
parallel. Production API model alias is `hy4.1-flash`; the production route uses
the existing shared API-key secret. Do not deploy without explicit approval.
