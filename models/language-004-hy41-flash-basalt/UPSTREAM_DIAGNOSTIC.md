# Draft upstream issue: native Hy4.1 Flash startup SIGSEGV on Modal PRO 6000

**Draft only. Not submitted.**

## Reproduction

- Source: jesdga95/basalt commit 45e8a619fe1e4af994dc02286d91049dcde74857.
- Linux x64 Ubuntu 24.04, GCC13.3, CUDA toolkit13.4.92, static cudart,
  SM120, CMake release with BASALT_MODELS=hy4flash.
- One NVIDIA RTX PRO 6000 Blackwell Server Edition, 97,887MiB,
  driver620.70.10; AMD x86-64 AVX512 available, cgroup v1.
- Standard public pack: jesdga/Hy4.1-flash-Basalt,
  revision 1386b3f246767544392aa8f3c6ee0312dfd8689a,
  Hy4.1-flash-NVFP4.basalt (158,758,767,345B).
  SHA-256 42674d2f959a6d58eefc5b0c3e20f8ebad08a1a5c901623c761bf328befe44eb,
  independently checked by reading the entire file. Not the modified pack.

Native planner (confirmed exit0 in the same GPU container):

    basalt --serve --model /path/Hy4.1-flash-NVFP4.basalt --gpu 0 --kv fp16 --max-context 8192 --max-running 1 --spec 8 --suffix-draft 0 --ple-io ram --gpu-plan

Result: verdict fits, all 20,992 routed experts planned on GPU, GPU used
92,068,497,572B, Engram host63,360,615,936B, planner elapsed2.281s.
This is a memory plan, not a successfully loaded model.

The actual failed server-spawned child command (path redacted only):

    basalt --serve --model /path/Hy4.1-flash-NVFP4.basalt --kv fp16 --max-context 8192 --spec 8 --suffix-draft 0 --ple-io ram --max-running 1 --gpu 0 --grammar on

Native child returncode -11 (SIGSEGV). The last/only native log entries
were Linux driver13.5 / runtime13.4 and the visible PRO 6000. No crash
backtrace, CUDA OOM diagnostic, model-weight progress, or READY. The
HTTP server stayed alive with loaded=false; we stopped it rather than
retrying or sending a request.

Before the loader, a separately compiled static CUDA13.4.92 probe on the
same container confirmed driver/runtime query, device count, device
attributes, context creation, memory info, 64-byte mapped host allocation,
device-pointer lookup, free and context reset, all CUDA success, exit0
in 0.302s. This eliminates a blanket inability to initialize CUDA but
does not validate the engine's stream/event or larger allocation paths.

The planner succeeds whereas actual startup fails after GPU detection.
We have not recovered the exact program counter. We would appreciate
guidance on a low-cost instrumentation or debug-symbol build to isolate
wait-abort initialization, memory-watchdog startup, Loader.prepare,
or Hy4Model::plan, before any further large model read.

The original run on an earlier Modal container showed the same last two
native log lines, but its older server wrapper masked the exit status.
No claim is made that CUDA13.4 or host memlock is the direct cause.
No model-specific source modification was applied; only diagnostic
logging of the existing native startup exit status and argv was added
to the Python server.

## Follow-up: official release CUDA13.0.2 also reproduces

Same pinned Basalt source and model-only build flags, NVIDIA official
CUDA13.0.2 devel Ubuntu24.04 base, actual nvcc13.0.88 and driver620.70.10.
The same physical GPU model and standard pack verified, actual binary SHA
9f9684be887c93c20216d123ba69517a69df90022d5011f90362ba350ec30cf4.

Basic CUDA probe passed (0.223s); native memory plan also passed (1.076s),
identical 20,992 experts and planned GPU/Engram sizes. The actual native
engine still exited -11 immediately following Linux CUDA driver13.5 /
runtime13.0 and GPU detection, without READY or any weight-loading progress.
Peak observed GPU usage559MiB, cgroup RAM1124MiB, entire invocation5.602s.
The strict HTTP acceptance saw loaded=false and stopped the server without
any inference requests. No stack or core available. Both toolkits therefore
show the same failure boundary. An actual fault instruction and a targeted
native diagnostic are still needed; changing to the official toolkit is
not sufficient. No further test was performed.

## Merged upstream PR versus this startup crash (2026-12-28)

[PR #4492](https://github.com/jesdga95/basalt/pull/4492) is merged. [Git ancestry](https://github.com/jesdga95/basalt/compare/1df58a0a87857f09e90efcdc5eb49190e122b02c...45e8a619fe1e4af994dc02286d91049dcde74857) shows our binary's source is 559 commits ahead and 0 behind its merge, not missing that work. The reported single 96 GB workstation run in that PR used modified L3Digital weights, a different build and driver 620.73.04. [The following 20 upstream commits](https://github.com/jesdga95/basalt/compare/45e8a619fe1e4af994dc02286d91049dcde74857...ba78c5dfd) include Hy4 STQ and split sizing, not a documented fix to this pre-planning crash.

The PR also links a [standard pack](https://huggingface.co/jabbatheduck/Hy4.1-Flash-Basalt/tree/a05321a35df2cf023e7a130c97ae03e6c47bf176). Compared with [our pinned standard pack](https://huggingface.co/jesdga/Hy4.1-flash-Basalt/tree/1386b3f246767544392aa8f3c6ee0312dfd8689a):

* The overall files differ by 276 bytes. Both v2 headers give the same size **and digest** for 12 of 14 sections, including dense, experts, Engram, DFly, GGUF and all tokenizer sections. These are header-reported hashes, not a new payload rehash.
* Only the metadata and vision projector differ. The metadata JSON differs in eight paths: general name, tags, three license fields, sources, expert-variant label and projector length. The Hy4 validation fields and tensor layout match. Vision was off in the failing service. Exchanging or redownloading the pack is not justified by this evidence.
* The comparison read only 64 KiB of directory per file and their named JSON metadata in strict HTTP 206 ranges (each at most 1.4 MB). Both metadata digests were independently verified. No weight section was downloaded.

**New real CPU evidence, not GPU acceptance:** On the cached official CUDA 13.0.2 image, the unmodified upstream C++ watchdog and GGUF read/validate/describe routines were independently exercised against the same read-only Volume pack. They returned normally in 0.952 s including a 450 ms watchdog wait: 42 layers, 512 experts, hidden size 3072, vocabulary 120832. This does not reproduce the full native process or its CUDA interactions. No inference has passed.

### Next decision: one bounded native trace, not another blind retry

`native_trace.py` uses the **existing** image, built-in CUDA-GDB and exact same SHA-checked release binary. The existing ELF symbol table yields function/offsets, not necessarily source line numbers. It makes no production changes and needs no rebuild, HTTP endpoint, download or core dump.

From this model directory with the project's Modal Python environment, the default command is CPU-only and mounts **no** Volume:

```shell
python native_trace.py --image-id <retained-cuda1302-image-id>
```

CPU preflight registered all six breakpoints on the exact binary. Independent native fixtures verified (1) stop before a guarded function executes, (2) capture an intentionally signalled process's instruction, stack and final signal, (3) a handled signal is **not** labelled a terminal crash, (4) a missing mandatory breakpoint refuses to run. No GPU was requested.

Only with new, specific approval may the caller add `--approved-gpu-trace`. That runs one GPU function, no retries, on the existing pack mounted read-only, with the recorded native arguments. It stops at entry to `Hy4Model::plan`, before weight placement; at most four signal stops, 30 s per debugger session and a 90 s function timeout. Read the last `HY41_STAGE`, the **first relevant** faulting PC/function/stack, and the terminal signal together. A signal the program handles is not a root cause. Hitting the planning guard without a terminal signal means the earlier failure was not reproduced under this observation; it does not mean the model loaded. If the debugger cannot run, no untraced retry is attempted.

## Addendum: reproducible native startup failure without a debugger

**Observed on:** RTX PRO 6000 Blackwell Server Edition, 97,887 MiB,
SM120, NVIDIA driver 620.70.10 / CUDA driver 13.5, native CUDA runtime
13.0 (also 13.4 earlier), Ubuntu 24.04, GCC 13.3, glibc 2.39,
Modal GPU container. Basalt commit 45e8a619fe1e4af994dc02286d91049dcde74857,
hy4flash-only SM120 Release build. Standard pack
`jesdga/Hy4.1-flash-Basalt@1386b3f246767544392aa8f3c6ee0312dfd8689a`,
`Hy4.1-flash-NVFP4.basalt`, SHA-256
42674d2f959a6d58eefc5b0c3e20f8ebad08a1a5c901623c761bf328befe44eb.
Native argv (local model pathname substituted):

```sh
basalt --serve --model /path/Hy4.1-flash-NVFP4.basalt --kv fp16 --max-context 8192 --spec 8 --suffix-draft 0 --ple-io ram --max-running 1 --gpu 0 --grammar on
```

CUDA context and mapped abort-word initialization succeed, and native
`--gpu-plan` returns fits for all experts. The native child crashes before
loading weights, with SIGSEGV(-11). Ordinary source phase logging
isolated the boundary: ModelFile initial metadata successfully reads
and parses 4,360,945 bytes before CUDA. After CUDA device and abort-word
initialization, the first background RAM watchdog enters
`read_host_available_memory` in `src/platform/memory_available.cpp`.
A diagnostic handshake waits for the original first memory check
(with existing hard-exit predicates), excluding concurrent second
model metadata loading. The process still crashes before completing
the first `std::ifstream info(meminfo)` construction/open. A narrow C
stdio reader candidate successfully opens the same `/proc/meminfo`, but
the process subsequently crashes before the first sample finishes.
A CPU differential fixture verified identical output on 14 input
cases and 17 fields, including cgroup limits; CPU metadata with the
original background watchdog passed. No production guard bypass, no
root-cause claim, and no successful inference or OOM observed.
This indicates the native failure window, but not whether its underlying
cause is process state or a particular runtime/driver issue.

**Expected:** first watchdog reading completes normally while preserving
all RAM/commit failure guards, then model loader continues to READY.
**Actual:** SIGSEGV during first watchdog memory reading after CUDA. A
different toolchain alone and a C stdio substitution do not resolve it.
**Suggested upstream investigation:** minimal standalone native
initialization plus the identical original watchdog on the affected
environment, preserving all memory checks. No public issue has been
submitted. Further GPU experiments should wait for a new causal
hypothesis. See README for source-level reproducer and exact receipts.

### Official alternative entrypoints and successful PR comparison

Read-only pinned source inspection:

- `src/program/engine_session.cpp:105` constructs the child process
  as the native Basalt executable followed by `--serve`.
  `basalt-bench` therefore uses the same startup watchdog and model
  loader, not a second engine or independent protected load path.
- `src/program/generate/configure.cpp:28-36` selects GPUs, runs
  `prepare_model_process`, then reaches `run_session_model`.
  The public non-serve generate mode shares the same loader but
  `src/program/cli/startup.cpp:226` explicitly enables the startup RAM
  watchdog only for serve mode. It is not a fix for the server, and we
  did not use it to load around that guard.
- The stdio experiment's last marker is after successful file open;
  subsequent operations include C stdio input, appending to a C++
  string, and the original C++ string-stream token parser. Because
  none individually has a failing pure CPU reproduction and asynchronous
  effects from CUDA process initialization remain possible, no specific
  locale, string, allocator or driver fault is established.

The merged [PR #4492](https://github.com/jesdga95/basalt/pull/4492)
describes actual standard-pack inference using a 5090 + 5060 Ti.
The detailed single 96GB test from Chris Purcell was a PRO 6000
Workstation Edition (600W), driver 620.73.04, context 8316, spec 6/8,
and a modified L3Digital target with Tencent drafter. Our Modal
Server Edition uses driver 620.70.10, context 8192, spec 8 and the
unmodified standard pack. Successful PR logs include CUDA13.0.88
and 13.4.92 builds, and a first-window latency difference was discussed;
that is not an explanation for the present early native SIGSEGV.
The GPU variant, driver/environment and build commits are distinct.
No direct performance or causation conclusion can be drawn.
No further GPU allocation was made for this comparison.
