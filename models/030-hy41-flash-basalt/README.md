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

The last command performs one short private acceptance (570s maximum function
time + 30s startup, no retries). It is not a service deploy. The build/weight SHA can run in
parallel. Production API model alias is `hy4.1-flash`; the production route uses
the existing shared API-key secret. Do not deploy without explicit approval.

## Acceptance record (2026-12-28)

One authorized private GPU acceptance, zhangchenzer/main. No public service.
The original cache volume was absent; a new model-store V2 volume was created
with explicit permission. This is a new cache, not reuse of the preceding
models' deleted volume.

| Stage | Observed result |
| --- | --- |
| Download via modal-benchmark 1.5.3 | One standard pack, 158,758,767,345 bytes, 307.872s (~515.7 MB/s) |
| Independent full-file SHA-256 readback | 210.319s, exact SHA above |
| CPU precompile | 402 C++/CUDA objects, 528.23s on cached CUDA base, SM120 only, no GPU |
| Native CPU preflight | Loaded pack metadata + all server args; hy4flash; DFly logit-correction rank128, vocabulary120832 |
| GPU | RTX PRO 6000 Blackwell Server Edition, 97887 MiB, driver620.70.10 / runtime13.4; one card |
| GPU outcome | **FAILED before weights loaded**; native engine exited, HTTP health alone returned 200, model listed as unloaded, chat HTTP503 |
| GPU invocation | 9.854s, peak sampled 4 MiB; this is not successful inference memory |
| Cleanup | Acceptance app stopped, tasks=0, owned and account containers empty |

GPU app: `ap-c8mX1Ca3BaeGsN5TK9PKOj`; call
`fc-01MAXZPBXE0J8ZNX97M1A8KQZ3`; 17:28:44–17:29:13 China Standard Time.
No valid TTFT, throughput, actual Engram allocation, context throughput or
expert residency can be reported from this run. No automatic retry; no
additional GPU run.

The native stderr log ended after two ordinary lines reporting Linux and
driver13.5/runtime13.4 and GPU detection. Pinned source
`src/program/cli/gpu.cpp:114-117` emits both before runtime device context,
mapped abort word, memory watchdog and model loading. This does not establish
an OOM; the native process did not provide a specific fatal message.
The official `serve/engine/process.py` prioritized the last ordinary log line
over the child exit status, so the original run's signal cannot be recovered.
The 022/023 v0.11.0 release recipe installs runtime13.5.76 and
cuBLAS13.8.1.7, but Basalt statically links cudart; the wheel version is not the
engine's actual runtime. The pinned official x64 SM120 release workflow builds
with CUDA13.0.2, versus this source build's CUDA13.4.92; neither difference
proves cause. 023 used the same RAM I/O flag successfully; Hy4's source
`src/models/hy4flash/model.cpp:622` independently implements the RAM table
path, not a forced GPU-resident table.

Diagnostic-only follow-up: the pinned build now logs the actual startup exit
code/signal and native argv separately, and `030` requires `/health` to
report `loaded:true` before requests. Existing model readiness policies stay
unchanged. An actual CPU-only pinned upstream ProcessEngine test with a fake
native child exiting 42 proved that the new diagnostic reveals exit code42 and
its exact argv even with the last line merely reporting GPU detection.
The diagnostic patch reused the compiled layer (2.93s new image layer).
A second CPU-only cache/model metadata preflight on that exact image, app
`ap-dDP0Y8SBzOO0vlRrTbHRPy`, also passed and recorded the exit42 fixture in
the receipt; an earlier receipt no longer permits the GPU entrypoint.
This fixes observability and false readiness, **not the native startup
failure itself**; a new GPU test requires separate authorization.

## One authorized diagnostic follow-up (2026-12-28, 17:42 CST)

The second explicitly authorized, bounded call was
`ap-crlgUgeBf43YepYVVxESLZ`, `fc-01MAY0EQW14BKZ09Z347MGN559`,
17:42:04–17:42:14, on the same GPU type, pack and precompiled CUDA13.4.92
environment. The host checks ran, but the new Python diagnostic logger used
a conflicting keyword argument (`event() got multiple values for argument
'name'`) **before either native CUDA probe could run**. Function elapsed
0.304s, sampled GPU memory5 MiB, cgroup usage94 MiB. This was our acceptance
script error, not evidence of a Basalt crash. No CUDA initialization,
model loading, or generation was attempted by that call. No automatic retry.
App stopped/tasks0, owned and account containers empty.

Original diagnostic result SHA-256:
`ce5ac6c0c8ad7c86676e1128856d701ada5b5bcddd1620573729f3be716f602b`.
Original diagnostic local log SHA-256:
`3edc329427a2d67b2d37783875d6661e9c868684e1fe0dd437ef4ea826ad15b6`.
These are the preserved failure artifacts; no fabricated token rates.

Host OS reported AMD AVX512, cgroup v1, memlock40 GiB. This limit does **not**
alone establish a problem for the full-size CPU Engram range. The native
Linux path (pinned source `src/core/ram_table.cpp:135-170`,
`src/core/ram_load.cpp:276-290`, `include/basalt/core/ram_load.hpp:108-113`)
allocates anonymous RAM, touches each page, then attempts portable mapped
driver registration; unlike OS working-set locking, upstream explicitly
documents that Linux's driver registration is not capped by process memlock.
If registration fails, the private RAM stays resident but may be paged out;
the code warns and continues. No evidence that this original first failure
ever reached that stage.

The acceptance logger conflict is corrected; the same public entrypoint now
has CPU-only fixtures for exactly one spawn, fresh receipt enforcement,
successful three-request control flow, first probe signal/timeout,
GPU-plan rejection/signal/malformed JSON, server-unloaded failure,
stdout/stderr capture and result receipt. They never execute GPU/HTTP I/O.
A real CPU diagnostic-wrapper subprocess fixture also runs as part of fresh
preflight. Future explicitly authorized diagnostics first run a statically
linked CUDA13.4 64-byte mapped-memory/context probe (20s) and native
`--gpu-plan` (30s) in the same allocated GPU container; no model load if
either fails. Startup timeout30s, function timeout570s. No second GPU retry
without a new explicit approval. The original native startup issue remains
unresolved.
