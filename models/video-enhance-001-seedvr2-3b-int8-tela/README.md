# SeedVR2 3B INT8-ConvRot (Tela v0.5.26)

Independent x2 video SR app, analogous to the existing 011 7B BF16 path, but uses the released native prequantized 3B checkpoint rather than on-the-fly quantization of 7B. [Pinned Tela CLI](https://github.com/sfumato-ai/tela/blob/v0.5.26/skills/tela/tasks/upscale.md) documents standalone -i + --upscaler with x2, INT8 and explicit VAE. [Pinned weights](https://huggingface.co/Comfy-Org/SeedVR2/tree/a31b4bb015e3c4c5e0f518cfbe071c808e3929ce).

```powershell
.venv/Scripts/modal.exe run models/video-enhance-001-seedvr2-3b-int8-tela/app.py --input-path "D:/videos/input.mp4" --output-path "D:/videos/output_x2.mp4"
```

- L40S single GPU; source video (MP4/MOV/MKV/WebM) with no more than one audio track. x2 MP4 only; existing 011 remains unchanged.
- Pinned 3.458 GB checkpoint and 0.501 GB shared VAE are prepared on a CPU worker in the existing `model-store` Volume. Existing correct files are reused after first verified preparation.
- SDK function names `prepare_weights()` and `upscale_video(input_key, output_key, scale=2)` match 011.
- Output dimensions, rate, audio track count and reported frame count are checked before atomic publication. The local download verifies SHA256/size and writes a metrics receipt and Tela log. This does not independently validate audio sync or restoration quality.
- Code/CPU checks only; real GPU speed and quality are not measured. Engine BUSL-1.1 and model license terms apply.


- Every CLI invocation runs CPU preparation; hash receipts allow unchanged assets to reuse cache without rehashing. Inputs are capped at 512 MiB (reference 32 MiB for TaoMate). Default result names carry a run ID; explicit results and sidecars must not already exist. The remote result metrics receipt commits with the validated MP4 on the Volume.

## 2026-12-25 GPU smoke

Short synthetic-video L40S inference passed; see [measured evidence and limitations](../../docs/tela-native-models.md).
