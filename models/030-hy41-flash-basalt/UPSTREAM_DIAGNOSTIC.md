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
