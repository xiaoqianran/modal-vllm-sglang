# 030 Hy4.1-flash · Basalt

## Current profile: official Basalt v0.12.0 (2026-12-29)

The production manifest now uses the upstream Linux x64 prebuilt release, not a local CUDA compilation. The signed release manifest pins commit `09a63c28966a905ba28752d74fd99a7ce970c961`, CUDA13.0.2 and the 88,526,560-byte archive SHA-256 `c8366c300cf896b3bf5221b9a15a52dae27735c1429af51ae7b4712e5f948244`. Verify the minisign signature against the upstream pinned public key and independently verify exact archive digest before extraction. The model pack and cache identity are unchanged. One RTX PRO6000, 8192 context, one slot, FP16 KV, RAM Engram and text-only mode remain; `--spec 6` follows the upstream DFly2.1 documented five drafts plus anchor cap. Host RAM defaults to 160GiB, the proven one-shot allocation.

```powershell
uv run python run.py inspect 030
uv run python run.py download 030 --check-only --execute # CPU cache check only
uv run modal run models/language-004-hy41-flash-basalt/release_preflight.py --receipt release-cpu.json
uv run python run.py deploy 030 --dry-run
```

The preflight uses CPU only, verifies native version/flags, signature, loader/cuBLAS, cached pack size/metadata and Python server settings. It does not rehash the entire 159GB file or execute GPU inference. CPU evidence: app `ap-htvamdRofoiB23ChRFpHaj`, call `fc-01MAZSF357J9WW3GBXX8AZ703K`, 71s wall including image construction, 3.846s preflight. Binary SHA256 `9bf8138d9216e973a76b739c3573ffb35cc3cf8d735a8dc83ed98833f53a20e5`. Signature, cuBLAS, native flags, server configuration and Python doctor passed. Cache inventory 0.396s, fingerprint `9895908788e45965e8cd4943dc8380555ea75e996d50ac26046340b2d6ab41c0`; existing 158,758,767,345 bytes, metadata hy4flash with DFly logit correction rank128/vocabulary120832, no new download. App stopped, owned and account container lists empty. Receipt SHA256 `b725990e3312feeba0552b3d3f6598927114866d8d83d57fac315f1d0fe47bff`. No GPU allocated.

## Official-release single-GPU acceptance (2026-12-29)

**Passed**, using the signed upstream binary and the unchanged NVFP4 pack on one RTX PRO 6000 Blackwell Server Edition (97,887 MiB, SM120, driver 620.70.10). This private acceptance did not deploy a public endpoint. Native GPU planner returned fits: all 20,992 experts, predicted GPU allocation 92.068GB (85.75GiB), host 147.331GB (137.22GiB). Actual loading 144.4GiB in 76.2s, loaded health at 82.237s; peak sampled GPU 88,911MiB and cgroup host memory 141,872MiB (138.55GiB), 187 samples. Requested 160GiB host memory (not a hard cap; billed allocation may differ from actual usage), now the default for this model only. The previous 128GiB would be below observed peak and is not validated for this workload. The engine reported expert hit 100%, PCIe 0% for all three requests; the native placement log also reports the 78.2GiB RAM staging and 59GiB RAM n-gram table.

| Request | Completion tokens | TTFT | Total | Client decode | Native reported rate |
| --- | ---: | ---: | ---: | ---: | ---: |
| Cold explanation | 160 | 3.2065s | 4.6563s | 111.089 tok/s | 42.5 tok/s |
| Warm structured JSON (1–40, validated) | 84 | 0.1184s | 0.4104s | 285.277 tok/s | 278.5 tok/s |
| Warm ordinary prose | 511 | 0.0853s | 4.9769s | 104.275 tok/s | 104.3 tok/s |

Local loopback streaming, output tokens including reported reasoning (zero here), client decode computed after first content event; native rate is a different server metric. No claim of public-network latency or sustained 285 tok/s for ordinary prose. Missing/wrong/correct native bearer authentication 401/401/200. All outputs satisfied the bounded workload. No model download, no second GPU, server exit 0, function elapsed 101.53s. App ap-KiR48XhDhcq6jvJVwzHY0J / call fc-01MAZT2GCRGSXXQR6MSP2K2QMY ended 10:31:07 Beijing; app stopped/tasks0, account container list empty. 128s app lifetime at the earlier GPU-only estimate $3.42/hour gives about $0.122 (not invoice, excludes CPU/RAM/storage). Raw receipt SHA-256 f59aa0558ee86698b3834a61c60af1151c07b6b8c04e712dadd611ccf8ef1112; log SHA-256 798e8b3ff08630435289409a808fc345e83e96c54350d5d37be9b6dd347a71f8, preserved locally. SDK reported a final log-drain timeout **after** the successful receipt and server stop; independent app list confirmed stopped.

To repeat only after explicit GPU approval:

```powershell
uv run modal run models/language-004-hy41-flash-basalt/release_acceptance.py --approved --cpu-receipt release-cpu.json --receipt release-gpu.json
```

The acceptance checks the pinned CPU receipt identity, native binary SHA, cache fingerprint, GPU plan, and loaded health. One GPU, max1/min0/retries0, 650s upper function bound. The receipt hash gate intentionally binds to the actual CPU acceptance receipt (fresh receipt requires independently verifying identical static fields). Other hardware, larger contexts, multiple slots, vision and public deployment remain unverified.

## Historical source-build investigation (superseded)

The following records refer to the earlier 45e8 source build. Its isolated configuration is preserved as `source-diagnostic.json`; the historical acceptance and phase probes use that file, not the new release manifest. Do not use the historical commands as release acceptance instructions.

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
uv run modal run models/language-004-hy41-flash-basalt/acceptance.py --stage build --receipt build-receipt.json
uv run modal run models/language-004-hy41-flash-basalt/cache_preflight.py --receipt cache-receipt.json
uv run modal run models/language-004-hy41-flash-basalt/acceptance.py --stage preflight --cache-receipt cache-receipt.json --receipt cpu-receipt.json
uv run modal run models/language-004-hy41-flash-basalt/acceptance.py --stage gpu --receipt cpu-receipt.json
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
The 022/023 historical v0.11.0 release recipe installed runtime13.5.76 and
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

## Final authorized native diagnosis (2026-12-28, 17:48 CST)

The last authorization was used exactly once. App
`ap-R9jawL9vZOt6kzQB6CvRXd`, call `fc-01MAY0THYK1CCC1CB24S7R9N7F`,
17:48:23–17:48:48, same zhangchenzer/main, fixed pack and SM120/CUDA13.4.92
build. Rebase changed the CUDA fixture source's newline encoding and therefore
rebuilt only its small CPU layer (4.03s) and env layer (1.72s); the large
Basalt build and model cache were reused.

| Stage | Measured result |
| --- | --- |
| CUDA context and mapped host-memory probe | **PASS**, exit0, 0.302s, empty stderr. Driver13.5/runtime13.4, one device; device selection, free memory, 64B mapped host allocation, device pointer, free and context reset all passed. |
| Native GPU memory plan | **PASS**, exit0, 2.281s, empty stderr, verdict fits. |
| Native formal engine startup | **FAIL**, confirmed child returncode -11 (SIGSEGV), model unloaded, no READY. Server's health returned loaded=false; no inference request sent after failure. |
| Function | 5.401s; sampled peak VRAM559MiB and cgroup RAM1153MiB (includes probes, not loaded weights). |
| Cleanup | App stopped/tasks0; owned containers and account containers empty. |

The actual native plan estimated 20,992/20,992 routed experts on GPU,
83,581,075,456B expert placement; 8,367,873,184B dense weights, 119,548,932B
FP16 KV at 8192 tokens, 92,068,497,572B (~85.75 GiB) GPU used, plus 536,870,912B
reserve. Engram in host RAM: 63,360,615,936B (~59.01 GiB), total projected
host budget 147,331,048,960B (~137.22 GiB). Planned native FP16 context:
32,768 tokens with all experts resident, up to 1,048,576 tokens with other
placements. These are **native planner estimates, not measured resident
memory, real maximum-context acceptance, or proven inference**.

Failure: the native engine stderr file contained only Linux CUDA
driver/runtime and GPU detection lines. The actual child argv appended
`--grammar on` and passed the same model, FP16 KV, 8192 context, spec8,
suffix-draft0, RAM PLE, one slot and GPU0 as the plan. The Python API
server exited normally after the failed child was detected. No TTFT or
token/s can be reported and **do not deploy** this configuration.

Result JSON SHA-256:
`2f64e1ae61fd3a8a3b13aba9164af8348130d6c5e4f332a68bbc52acd8becd2f`.
Recorded local log SHA-256:
`2294bd78690836cc7cda112b0167c496ccf57a1c8f43e046fac344d2c69c06b4`.

### Fault boundary and next route (no further GPU authorized)

Pinned source comparison:
- `src/program/cli/startup.cpp:174-199`: normal mode builds EOS and grammar
  forms before GPU detection, unlike the planner. The observed last GPU
  line proves normal mode reached the subsequent GPU selection stage, but
  cannot exclude earlier memory corruption.
- `src/program/cli/gpu.cpp:89-102`: planning gets each free device's memory
  with a CUDA context, calls the native memory planner and returns before
  model startup. Normal mode proceeds after the two observed lines through
  the device attributes and mapped abort-word initialization. The separate
  CUDA probe proved the basic API calls work, not that Basalt's native
  implementation or CUDA stream/event path is fault-free.
- Normal startup then executes the memory-watchdog preparation
  (`cli/startup.cpp:219-230`), native GGUF validation/description
  (`generate/adapter.cpp:472-507`), loader creation with nonblocking
  stream/event preparation (`model/start.cpp:16-39`,
  `core/loader.cpp:507-525`, eight default threads), and Hy4 model planning
  (`models/hy4flash/model.cpp:425-661`) before the first dense-weight log.
  The latter includes embedding, dense/DFly GPU buffers and Engram RAM
  preparation. The signal may be in any of these; there is no exact fault
  instruction or stack in the available logs. No native OOM diagnostic was
  reported. Do not mistake the sampled peak for proof of which API faulted.
- The server's `child_env` sets PCI bus ordering and CUDA visibility, with
  one selected GPU. No explicit CPU worker override or graphics interop
  flag was passed. The post-run Modal graphics-capability warning is not
  established as causal; the real CUDA probe and plan passed. The source
  has no CUDA graphics-interoperability call in these paths.

The recommended next production route, if the owner separately requests
it, is the vendor-documented vLLM or SGLang path with **Tencent's original
INT4 safetensors**, not the native .basalt pack. The official
[Hy4.1 Flash recipe](https://github.com/Tencent-Hunyuan/Hy4.1-flash#inference-frameworks)
shows TP8 deployments for both backends; it does not establish a single
96GB-card run. Another future *research* direction is rebuilding the
same pinned Basalt commit with official Linux SM120 release CUDA13.0.2
and symbols/instrumented startup boundaries, but there is no evidence yet
that this change fixes the defect. Do not authorize resources based on that
hypothesis alone. A runnable minimal upstream issue draft is included in
[UPSTREAM_DIAGNOSTIC.md](UPSTREAM_DIAGNOSTIC.md) for review; nothing was filed.

## CUDA13.0.2 release-environment CPU-only comparison

The upstream release workflow at the pinned Basalt commit uses CUDA13.0.2
for Linux x64 / Ubuntu24.04 / sm120. Its current Dockerfile instead defaults
to the CUDA13.4.3 image. The previous experiment used CUDA13.4.92 from that
newer toolkit. This variant follows the release workflow's toolkit version
while retaining the **same model-only source build settings** as the earlier
experiment (Hy4Flash only, Ninja Release, GCC13, SM120, four compile workers,
same source revision, native diagnostic patch and upstream uv lock).
The upstream release selects all supported models, disables CUDA RUNPATH
for distribution archives and uses ccache; we intentionally retain the same
Hy4-only/RUNPATH/source recipe as the earlier CPU build. The official tagged
v0.11.0 release asset is based on an earlier commit (14a54d72), not the
pinned Hy4.1-capable source 45e8a619; therefore a source rebuild is needed.

The opt-in acceptance overlay is [cuda1302.json](cuda1302.json). Its pinned
NVIDIA Linux AMD64 manifest is the official
`13.0.2-devel-ubuntu24.04` variant, digest
`sha256:0eee3094c71518ad31d011a594ae6ed6de72959ee07e318cb31cffe71690e90c`.
It changes only the base image and acceptance-profile environment marker;
model, cache namespace, exact native flags and build commands are unchanged.
Production `model.json` remains pinned to the previous 13.4 environment.
The new profile defaults to CPU-only at both local and remote entrypoints
and registers no GPU requirement unless explicitly authorized for a bounded
one-shot diagnostic. It does not deploy any service.

CPU-only commands on PowerShell (use existing, authorized Modal profile):

```powershell
$env:HY41_CUDA_PROFILE = 'cuda1302'
uv run modal run models/language-004-hy41-flash-basalt/acceptance.py --stage build --receipt cuda1302-build-receipt.json
uv run modal run models/language-004-hy41-flash-basalt/cache_preflight.py --receipt cuda1302-cache-receipt.json
uv run modal run models/language-004-hy41-flash-basalt/acceptance.py --stage preflight --cache-receipt cuda1302-cache-receipt.json --receipt cuda1302-cpu-receipt.json
Remove-Item Env:HY41_CUDA_PROFILE
```

The independent CPU hash reads the already-cached model, without downloading
the payload again. The variant checks the exact native source/version, CUDA
release, GCC/glibc, dynamic cuBLAS ABI loading, binary SHA/symbol table,
official pack metadata, native argument parser and CPU-only control/exit
fixtures. It does not establish that the prior SIGSEGV is repaired; a later
GPU acceptance requires separate explicit authorization and a matching
CPU-verification receipt. No service uses the alternate environment by default.

### Actual CPU-only acceptance, 2026-12-28

All three CPU apps completed, no GPU allocated and no endpoint deployed.

| Stage | Measured result |
| --- | --- |
| Official NVIDIA OCI import | 44.34s (copy7.95s) |
| Python injection / Linux dependencies | 6.26s / 38.72s |
| CUDA13.0.2 native source compilation | **402/402** compile/link steps, 452.54s, compiled image layer `im-Yl4H9xmCu5QRcKP77KYjka` |
| Upstream locked Python dependencies / diagnostic patch | 4.66s / 5.50s |
| CUDA-probe CPU compile / final environment | 3.49s / 2.18s |
| Complete build/CPU fixture app | 18:12:34–18:22:27 CST (593s wall), `ap-XWCiwnOfLREzfhTAJH7FR7`; final environment image `im-K7xQPmNzyRuLLsPUtttGVp` |
| Independent same-pack SHA readback, parallel with build | 158,758,767,345B in 201.084s; SHA and fingerprint above identical; `ap-WaGN0aKW0z0bPU7j5HOwPC` |
| Final native pack/CPU ABI preflight | 0.921s native metadata/args; `ap-JXzFdvJQLmTzu9Ia6Ob8tq`, 18:22:36–18:23:06 CST |
| Local CPU non-music regressions | 1043 passed, 6 skipped, 363 subtests; Modal1.7.1 / modal-benchmark1.5.4 |

Actual toolchain: CUDA13.0.88 (toolkit13.0.2), GCC13.3.0, GLIBC2.39,
Python3.12.15, uv0.14.0, Basalt version v0.11.0 (45e8a619fe). Native
binary SHA-256 `9f9684be887c93c20216d123ba69517a69df90022d5011f90362ba350ec30cf4`;
ELF function symbol table is present, however no DWARF debug-info section
in the Release build. Both cuBLAS and cuBLASLt shared libraries actually
loaded in CPU runtime; no missing native dynamic libraries. The bound
same standard model metadata reports Hy4Flash, DFly2.1 rank128 and vocab120832.
CPU native startup-exit fixture returned42; diagnostic subprocess exit0 and
SIGTERM(-15) fixture preserved output correctly. The CUDA GPU probe is compiled
but not executed. The original 13.4.92 comparison build was 528.23s;
different CPU workers/times mean this is not a controlled speed A/B.

CPU final receipt SHA-256:
`125634eccfd23e5c816a6aa2077c902c579f63db768a4882bdd04894e5575781`.
Cache rehash receipt SHA-256:
`d64db38b55c54968b147c7d5972a83e98d99c02c0d40aebce4336670af216ed6`.
CPU build log SHA-256:
`124527e8f689a52a1091f7b8fcf1ac37856d952bb42e411c7975264277fc2d36`.

All three Apps independently confirmed stopped with tasks0 at 18:23:06,
account containers empty; the validated 158.76GB pack remains in model-store.
No new GPU test, real model load, or throughput was performed. This establishes
a reproducible CPU-built alternative but not a fix for the earlier native
startup SIGSEGV. The previous production profile remains unchanged.

### One separately authorized GPU comparison on CUDA13.0.2, 2026-12-28

The owner subsequently authorized a single bounded diagnostic GPU call.
The opt-in gate additionally verifies the exact CPU-proven native binary SHA
on the actual remote worker; absent the explicit one-shot approval marker
the alternate profile still has no GPU reservation and refuses GPU calls.
Default production `model.json` was not changed. No model re-download,
large-image rebuild, persistent service or automatic retry occurred.

App `ap-uswekdnEKofu14zm4TJ1p1`, call
`fc-01MAY34391RTFDG996QF0DJKVR`, 18:28:41–18:28:58 CST. Same standard
NVFP4 pack and fingerprint, same pinned source, same PRO6000 Blackwell
Server Edition 97,887 MiB/driver620.70.10, 8192 FP16 KV, slot1, spec8,
suffix-draft0, RAM PLE; rebuilt official-release toolkit13.0.2 compared
with the earlier toolkit13.4.3 recipe.

| Observation | CUDA13.4.92 | CUDA13.0.88 (13.0.2 toolkit) |
| --- | ---: | ---: |
| Basic CUDA context + 64B mapped allocation probe | PASS, 0.302s | PASS, 0.223s |
| Native GPU memory plan | PASS, 2.281s | PASS, 1.076s |
| Planned VRAM bytes / expert count | 92,068,497,572 / 20,992 | identical |
| Planned Engram host bytes | 63,360,615,936 | identical |
| Native engine child | SIGSEGV (-11), before READY | SIGSEGV (-11), before READY |
| Function elapsed | 5.401s | 5.602s |
| Peak sampled VRAM | 559MiB | 559MiB |
| Peak sampled cgroup RAM | 1153MiB | 1124MiB |
| Actual generation or speed | Not available | Not available |

Both native logs contain only Linux CUDA version and detected GPU lines.
The CUDA13.0.2 HTTP server exposed loaded=false and the diagnostic stopped
without sending an inference request; no child auto-restart. GPU allocation
was released after one call, app stopped/tasks0, owned and account containers
empty. Neither native log contains a useful backtrace or program counter,
and no core was saved. A native stack cannot be recovered from the now-stopped
container.

**Conclusion:** matching the official release toolkit did not fix this
reproducible fault. It rules out a simple switch from 13.4 to 13.0.2 as a
sufficient remedy, not every possible driver/engine interaction. Native plan
and simple CUDA calls remain healthy; the unresolved fault is after GPU
detection and before the first model weight-loading log. The previous source
boundary analysis in this document still applies. The precise future diagnosis
would be targeted native symbols and markers before/after
`wait_abort_try_init`, memory watchdog preparation, GGUF validation and
`Loader::prepare`'s CUDA stream/event calls, then individual Hy4 planning
stages. It needs a new separately authorized test; we do not recompile or
start another GPU here.

Result JSON SHA-256:
`3a094d4b68ecc20d1e063ccb23575592ec968fbc73d132ae2552fb9bd4b5d660`.
Raw log SHA-256:
`2a784a223dafe3d2abe7e50acc34653d8eeace3b1b168699edb7be8cb455d730`.

Offline entrypoint regression: the native control-flow fixtures run both
profiles (pass, probe/plan signal/refusal/timeout, malformed plan and
unloaded server), assert no continuation after failure, and confirm a stale
or mismatched CUDA13.0.2 binary receipt is rejected before spawn.
No further GPU authorized or started.

The merged-PR ancestry, two standard packs' section hashes, real CPU metadata
check, and the no-rebuild [native trace procedure](UPSTREAM_DIAGNOSTIC.md#next-decision-one-bounded-native-trace-not-another-blind-retry)
are recorded separately. GPU inference is still unverified.

### Ordinary source phase diagnosis, 19:32 CST

Instrumented a separate copy of pinned Basalt source with ordinary
stderr/flush stage markers, preserving the same native settings and
CUDA13.0.2. Reused prior CMake intermediates from
`im-Yl4H9xmCu5QRcKP77KYjka`; 23 incremental compile/link steps took
19.32s. Original source, production configuration, model cache unchanged.
CPU metadata/exit42 fixture passed; seven offline control-flow tests passed.

One bounded native launch, app `ap-k4Hcdaj6Zw2oSzUz74hGmy`,
19:32:27–19:33:04, child duration13.732s, SIGSEGV(-11).
All CUDA attributes, get/set device, mapped abort-word alloc/write/device
alias and restore succeeded. RAM-watchdog start and stdio conversion
completed, driver adapter/session entered; last line `session.begin`,
before `session.gguf.begin`, before Loader or weight allocation.

Result SHA-256 `43ad73f5ff353497cf4f4aa75a71212e2820a69ab3a4fcb671a976d5f12dfda4`,
log SHA `47cc0c5f89afe4f9056af8eff2ef70acf18849d0b7daedfddd1d94f24ef16fa5`.
App stopped/tasks0, owned/account containers empty.

An independent CPU harness linked to the same original platform/model_file/
artifact libraries opened the exact cached model, parsed metadata and
registered/constructed its GGUF view three times without watchdog and
three times with actual watchdog, all exit0 (0.716s / 0.586s).
ModelFile=240B, Json=136B, CPU stack rlimit unlimited, compiler
`-fstack-usage` on original translation unit reports
run_session_model=2272B dynamic,bounded. CPU result SHA
`cb79e24628e04f694c7c1de80c857846975f207f208e5c8c85ef3892db61068a`.
CPU app `ap-foCYcGo03Uj2TJi2i72XUx` stopped19:35:28/tasks0.
This narrows the unresolved failure to the first native model metadata
calls after successful CUDA initialization or asynchronous work in that
time window; it does not establish object stack overflow, corrupt model
metadata or watchdog causation. A second specifically authorized bounded
source-marker run will distinguish the individual calls and first watchdog
sample. No production change.

### Detailed native startup diagnosis, 19:39 CST

A second bounded run added individual ModelFile construct/open/load_meta/
register_gguf_view markers and first watchdog memory-sampling markers.
Incremental CPU build (10 steps, 13.69s) and nine isolated control-flow
tests passed. CPU receipt SHA-256
`c9509c599e86baddfca1cc7e044e88515eb2aacf6e5ab5b49b1bd54fd85ba1b9`.
GPU app `ap-osnV44uhneYatrd17R59dq`, 19:39:26–19:39:37,
single native child SIGSEGV (-11) after 0.910s; no READY/no inference.
ModelFile construction and open succeeded. The last observed main-thread
marker was `session.meta.begin`; the background watchdog concurrently
reached `watchdog.meminfo.begin`. Neither returned. This cannot by
itself establish which thread faulted. Both pure CPU operations had
independently passed in the earlier harness. GPU initialization and pinned
abort word setup again succeeded. No model-weight loader or CUDA allocation
was reached. App stopped/tasks0, own/account containers empty.
Result SHA-256
`cb5ea043a869da7f89cdfc895d9c072e00a64d7dcc58e7f59b86bfa2360f471e`;
raw log SHA-256
`2b9ccf85ede09712457e0c338e7c103f2fb0607ae5de9bbef9efb2e52af87aea`.
The first watchdog sample handshake variant is diagnostic only:
it preserves every original RAM/commit guard and subsequent 100ms period,
and waits for its first completed check before entering ModelFile.
Production remains unchanged.

### First-sample isolation and stdio experiment, 19:43–19:48 CST

A diagnostic build waits for the original watchdog to complete its first
RAM/commit check before allowing model loading. No watchdog predicate is
disabled, and subsequent 100ms checks remain unchanged. CPU harness
completed three cycles and three metadata/GGUF reads in 0.616s; metadata
section size 4,360,945 bytes. Incremental build 31.15s. CPU receipt SHA-256
`c3ab04c00283e4cd6b1b7035392b922137a84fbeb0a27cde7cbfe469d6b1a5bb`.

The isolated GPU run ap-PR8SBhtWTCg0QqMrKvFGzE (19:43:30–19:43:40)
read and parsed the exact metadata before CUDA initialization. CUDA and
mapped abort word setup succeeded. With the main thread now waiting for
the first watchdog check, native SIGSEGV(-11) after 1.110s occurred after
`watchdog.meminfo.begin` but before the `std::ifstream` constructor/open
returned, with no second model metadata access. This proves the fault
window is the first watchdog memory reader after CUDA initialization,
not overlapping metadata loading or a weights/VRAM allocation failure.
It still does not establish the precise corrupted state or library
implementation fault. Result SHA-256
`b4ee4ea9e1012ed4ffcb41fec2b3ac06dd851a81783bb2004798342adda27231`,
log SHA-256
`130533b0701a393215ab263e476395748bc0bd3ce7433a7f935c1dae163bf915`.

A narrow diagnostic candidate substitutes the upstream platform
`open_file_utf8`/C stdio line reader for the single observed ifstream
reader. Original C++ token parsing, missing/overflow handling, CMA,
cgroup, guard predicates and 100ms monitoring remain unchanged. CPU
differential test compared 17 fields (including success and RAM usability)
on 14 cases: real meminfo snapshot, capped/uncapped, missing, malformed,
overflow, wrong units, zero, repeated, tabs/CRLF, nonterminated line and
100,000-character irrelevant line. All 238 output fields matched;
the 48GiB limit with 8GiB usage remained 40GiB available.
Comparison SHA-256
`6f8936b1579de2e970df4633d2de30e186d30d42f4136e62e729ce50b31690df`.
Binary SHA
`53b9c87547e0dfd3109a5a5f6523e69ed25b8d052fc635a0fe6d9443e11130c5`,
immutable native image im-xcmiGcv0IgQ130aSsPEOOs.
A separate opt-in acceptance profile `stdio1302` reused that binary,
verified CUDA 13.0.88/GCC 13.3/glibc 2.39/ABI and exact model cache.
CPU acceptance receipt SHA-256
`db5557a6d3df57a3ee330fbdb342601211bdac5b0107f1840f46b6d1a190d0a0`.
39 offline tests passed, including all three profiles' full entrypoint
control-flow fixtures and explicit approval/receipt guards.

The single authorized private full-model acceptance
ap-MEx8vagDd1M3DHaJqPLMt5 (19:48:12–19:48:25) failed.
CUDA context probe 0.236s, native GPU plan 1.887s, both passed; all
20,992 experts fit per plan. The original and stdio paths are
differential-equivalent on CPU, but stdio only moved the crash boundary:
`watchdog.meminfo.open.end ok=1` then native SIGSEGV(-11), before
the first memory sample completed, before second metadata or Loader.
Peak VRAM 3 MiB, process cgroup RAM sample peak 1,126 MiB, function
5.246s. No model READY, no token generation, no throughput result.
Result SHA-256
`197c01381eebf64a761bf37e63d3ddbe4710a7941bc73d03ff22a8996dd8f011`,
raw log SHA-256
`c6ff13ca113b0d620ef08643e967be68635f962452f41f4ee9cf1d48ade76cc2`.

All diagnostic/CPU apps stopped with zero tasks, owned and account
container lists empty; no production deployment, no weight redownload.
The stdio candidate is **not a fix** and is not the production default.
Do not continue blind paid GPU retries. The next useful path is upstream
minimal reproduction of the first native watchdog reader after actual
CUDA initialization on this environment or a separate supported inference
engine. An upstream report draft is maintained in UPSTREAM_DIAGNOSTIC.md; no external issue
was posted.

### 19:27–19:48 diagnostic resource close-out

Four one-shot GPU apps; each independently stopped, zero remaining tasks
and no owned/account GPU containers. No allocation or automatic retry
after the final stdio acceptance.

| App | Beijing app lifetime | App wall | Native / remote function time | Outcome |
| --- | --- | ---: | ---: | --- |
| ap-k4Hcdaj6Zw2oSzUz74hGmy | 19:32:27–19:33:04 | 37s | native 13.732s | SIGSEGV |
| ap-osnV44uhneYatrd17R59dq | 19:39:26–19:39:37 | 11s | native 0.910s | SIGSEGV |
| ap-PR8SBhtWTCg0QqMrKvFGzE | 19:43:30–19:43:40 | 10s | native 1.110s | SIGSEGV |
| ap-MEx8vagDd1M3DHaJqPLMt5 | 19:48:12–19:48:25 | 13s | function 5.246s | SIGSEGV |

Total app wall 71s. At the earlier estimated PRO 6000 GPU-only rate
of USD 3.42/hour, using the full app lifetime as a conservative GPU-only
time proxy yields approximately USD 0.0675; actual billed GPU time is
not available here. This excludes CPU/RAM, CPU-only build/preflight and
storage; it is not an invoice or exact whole-task cost.
Production model.json, default engine profile and cached weights remain
unchanged. The archived stdio profile is a failed diagnostic experiment,
explicitly gated and never selected by default.
