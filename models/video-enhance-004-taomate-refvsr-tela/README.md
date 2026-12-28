# TaoMate-RefVSR (Tela v0.5.26)

Reference-guided H3 latent lift and refinement, **not** the generic pixel-only SR endpoint. Uses the exact paired LoRA + latent upsampler from [TaoLiveAIGC/TaoMate-RefVSR (pinned)](https://huggingface.co/TaoLiveAIGC/TaoMate-RefVSR/tree/af5609462769ef88096229319e75963ed65e4c79) and the pruned INT8 Ref2VA H3 stack. Tela auto-detects this checkpoint, using a two-step Euler refinement (default denoise 0.5 and locked audio). [Pinned upstream CLI](https://github.com/sfumato-ai/tela/blob/v0.5.26/skills/tela/tasks/upscale.md#taomate-refvsr-2k-upscaling).

```powershell
.venv/Scripts/modal.exe run models/video-enhance-004-taomate-refvsr-tela/app.py --input-path "D:/videos/input.mp4" --reference-path "D:/images/reference.png" --prompt "Preserve the subject, motion and original scene; use <Picture 1> for fine detail." --output-path "D:/videos/output.mp4"
```

- Initial adapter supports one MP4 H3-compatible canvas at 24 fps (dimensions multiples of 32; 17k+5 frame count where reported), one PNG/JPEG reference, a positive prompt and x2 scaling. For example, 1024×576 → 2048×1152, 73 frames; or portrait. Seed defaults to 42. It is not a reference-free universal video upscaler; 3x and longer arbitrary footage need separate validation.
- CPU preparation caches published revision/size/SHA256-pinned assets in the existing `model-store` Volume. The paired TaoMate files are about 3.86 GB combined; shared H3 model + text encoder + VAEs are about 51.53 GB. Existing valid files are reused. No GPU allocation during preparation.
- GPU L40S, single worker, bounded lifetime; inference offline after preparation. Output dimensions/frame rate/audio stream count and known frame count are verified before moving the temporary MP4 into its result path. The integrity check does not prove audio sample identity or quality.
- Outputs include .metrics.json and .tela.log. Inference and output quality are pending real GPU acceptance; no measured speed claim from this integration.
- Engine BUSL-1.1 and H3 community/model terms apply. Intended for personal/local experiments, not blanket authorization for hosted inference.


- Every CLI invocation runs CPU preparation; hash receipts allow unchanged assets to reuse cache without rehashing. Inputs are capped at 512 MiB (reference 32 MiB for TaoMate). Default result names carry a run ID; explicit results and sidecars must not already exist. The remote result metrics receipt commits with the validated MP4 on the Volume.

## 2026-12-25 GPU smoke

Short synthetic-video L40S inference passed; see [measured evidence and limitations](../../docs/tela-native-models.md).
