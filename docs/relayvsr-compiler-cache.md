# RelayVSR compiler-cache validation (2026-12-24)

This is historical evidence from the isolated feature-branch experiment, not a claim that the compiler-cache implementation was integrated into the current main branch.

## Scope and method

Real Modal L40S, pinned LightX2V commit
`a013679eae617b47e5db207b253d8f018297e172`, immutable base image
`lightx2v/lightx2v@sha256:33b8493236e1fc62773aeaf074722e3d3f0e52c72cb3c70e400f576686747a04`.
The official RelayVSR X2 weights were already present; their two LFS SHA-256
values were checked in 10.695 s on CPU without downloading or copying
weights. The test used a separate read-only legacy asset mount and
isolated result/cache Volume. No production cache was published.

All arms used the exact same silent 1280x720 input, 16 frames, 16 FPS,
one second, SHA-256
`0224b83a61e97b430c996c7cf084eee113fc189dd6da10b3d60bc4556b31400c`.
A is a historical (not contemporaneous) original baseline with two
upstream warmup shapes. B, C, D and D2 use fresh sequential containers
on the same pinned image/config, not the same physical GPU.

| Arm | Mode | Engine pipeline s | Native total s | Runtime execution s | Submit-to-result s | Sampled peak MiB |
|---|---|---:|---:|---:|---:|---:|
| A historical | compile + warmup | 17.869 | 95.789 | 103.573 | 119.675 | 17,059 |
| B | eager, no warmup | 6.741 | 23.694 | 31.822 | 48.489 | 16,019 |
| C | compile, empty private cache | n/a | n/a | 52.689 | 69.679 | 16,196 |
| D | compile, different memory-class cache miss | n/a | n/a | 53.581 | 68.589 | 16,078 |
| D2 | compile, C seed restored | 6.318 | 41.787 | 61.318 | 78.579 | 16,120 |

C/D engine pipeline and native-total lines were not retained in the
verbose compiler logs; these values are not estimated. Historical A
reported 60.38 s upstream warmup and 5.61 s model load. B loaded in 5.23 s,
C 7.03 s, D2 7.65 s; model load, compiler cache identity and checkpoint
commit costs are distinct from the engine pipeline. The first immutable
base-image import alone took 445.64 s; B app initialization was 699.726 s
including image layers. Subsequent C/D/D2 app initialization was
5.375/10.171/8.226 s. These are not GPU billed seconds. No actual billing
receipt was available.

## Cache evidence

C recorded an empty-cache miss and actual FX graph misses. It produced a
26,204,160-byte immutable tar (852 files, 25,072,174-byte payload: 771
Triton, 79 Inductor including four FX graph files, two CUDA files).
Archive SHA-256:
`13890440511b2596140065cd4d3abbffc8fa7e14a3b20e068c323ed82bb79db5`.
Identity probe took 2.539 s, restore miss 0.014 s, packing 0.309 s.
Archive and manifest were read back and their SHA, counts and sizes verified.

C/B actual GPU memory class was 46,068 MiB; D was 49,140 MiB.
Both were NVIDIA L40S, driver 620.70.10. A complete manifest identity
comparison found only GPU total MiB differed, so D correctly did not
restore C's seed. D produced a separate equally sized archive (852
files; SHA-256
`8b64a09e92370bbacdeb39e90f3890e83d92e79469361eba728597e54eca5e96`).
The strict guard was not weakened.

The final authorized D2 container matched C's full identity
(`7b302539161db64e7f92e91e4b0d1270b17987bfb1343b848044b11829c87351`)
and restored C's exact archive in **3.066 s**. Its probe took 3.088 s.
The actual TorchInductor logs contained four FX graph cache hits
(including the same three keys that were misses in C). No seed was
republished. Runtime: Python 3.12.3, Torch 2.11.0+cu130, Triton 3.6.0,
CUDA 13.0, SM89, x86-64, GCC 13.3, glibc 2.39. CPU flags were matched;
the container reports CPU model name as unknown.

## Fidelity and decision

All five MP4 files were byte-identical (SHA-256
`7e85dbfe36fadfeaf53fd0d95c7f278be2d03e53b5ee9c6ebc09efa7b5b7953f`).
Independent FFmpeg decoding produced the same ordered 16-frame digest
`b7428b9afcafb88d0a9e8fec3128ad80881c788a806d98877912ad6ced5d9d11`
for all five arms. D2 vs historical A: PSNR infinite, SSIM 1.0.
This establishes identity on this synthetic fixture, not general model
quality or long-video behavior.

**Retain unchanged production defaults; do not integrate this experimental compiler cache yet.** The experimental eager and cached arms remain candidates for a future targeted comparison. Cross-container
cache restoration and actual graph hits are established; an end-to-end
speedup is not. The restored D2 pipeline was 6.318 s but runtime was
61.318 s vs C's 52.689 s (16.4% slower in this single observation),
with differing physical hosts, startup/commit latency, probe and restore
cost. Eager B was fastest end-to-end for this short fixture. Long-run
throughput, reuse across different durations and memory-class relaxation
need separate evidence before choosing a new default.

All five test App IDs (one CPU preparation, four GPU arms) were stopped;
owned and account-wide container lists were empty. Four original
outputs and both compiler archives were exported and verified before
deleting the temporary Volume. The original model volume was untouched
and remains available. No production deployments or cache writes.
