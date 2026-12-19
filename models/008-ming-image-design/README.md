# Ming-Image-0.2-Design

Single-GPU vLLM-Omni 0.34.0 / cu130 + Triton deployment. Text-to-image only. B300 2K generation has passed smoke tests; snapshot restoration and other GPU types require separate validation.

Stage 0 uses Triton MoE/attention and native sampling to avoid FlashInfer CUTLASS cold-start JIT. The Ming-specific dependency lock pins NVCC, CRT, NVVM and CCCL to CUDA 13.0-compatible versions. The image build compiles a CUDA probe including FlashInfer CCCL headers for SM90a, SM100a, SM103a and SM120a.


## Studio / tasks

Use the existing Atelier model selector or workflow `ming-design-t2i`.
The model's `resolution_profiles` is the shared source of truth for both Studio and the task planner.

| Preset | Aspect ratio | Native size |
| --- | --- | --- |
| 1k | 1:1 | 1024 x 1024 |
| 2k | 1:1 | 2048 x 2048 |
| 2k | 16:9 | 2560 x 1440 |
| 2k | 4:3 | 2432 x 1824 |
| 2k | 2:3 | 1664 x 2496 |

Default: 2048 x 2048, 12 steps, CFG 1.0. The task seed is optional and
deterministic when omitted. The existing project/Hugging Face delivery pipeline
handles formal artwork; GPU smoke-test files are not gallery entries.
