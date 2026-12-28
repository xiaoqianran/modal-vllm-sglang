# Tela SeedVR2 7B Sharp BF16 - L40S

Isolated Modal app for x2 video upscaling. Uses Tela v0.5.26, the Comfy-Org/SeedVR2 Sharp 7B FP16 checkpoint, Tela explicit BF16 mode, and the shared FP16 EMA VAE.

- GPU: NVIDIA L40S (Ada, sm_89)
- Model: seedvr2_7b_sharp_fp16.safetensors
- VAE: seedvr2_ema_vae_fp16.safetensors
- Output: x2; Tela standalone upscaler preserves source FPS and AAC audio.
- Weight storage: existing model-store Modal Volume, under /comfyui/models/.
- Results: outputs/seedvr2-7b-bf16-l40s/; includes .metrics.json with render time, peak VRAM and sampled GPU utilization.

The Tela archive pin matches the other v0.5.26 native adapters. The recorded 011 GPU smoke used v0.5.25; this pin update has only been verified locally, not benchmarked again on L40S.

## Run

~~~powershell
.venv/Scripts/modal.exe run --profile zhangchenzer models/video-enhance-001-seedvr2-7b-bf16-l40s/app.py --input-path "D:/videos/input.mp4"
~~~

Optional output path:

~~~powershell
.venv/Scripts/modal.exe run --profile zhangchenzer models/video-enhance-001-seedvr2-7b-bf16-l40s/app.py --input-path "D:/videos/input.mp4" --output-path "D:/videos/input_x2.mp4"
~~~

First invocation downloads the 7B Sharp checkpoint (~16.5 GB) and shared VAE (~501 MB) to the model-store Volume. Subsequent runs reuse them. This integration is isolated and does not modify existing model defaults.

本地输出默认不覆盖现有视频、日志或指标；请使用新文件名，或显式传 `--overwrite` 替换已有结果。输入原件始终受保护。
