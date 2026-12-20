# LightX2V RelayVSR X2 - L40S

独立 Modal 推理入口，使用 LightX2V 官方 RelayVSR X2 实现，BF16、单张 L40S，默认 2× 视频超分。

- GPU：NVIDIA L40S 48 GB
- Backend：LightX2V
- Model：lightx2v/RelayVSR_X2
- Weight cache：共享 model-store Volume，/sr-models/relayvsr-x2/
- Output：4K（输入 1080p 时），保留源视频帧率及音轨
- Runtime：Modal SDK 1.7.1

运行：

    .venv/Scripts/modal.exe run --profile zhangchenzer models/012-lightx2v-relayvsr-x2-l40s/app.py --input-path "D:/videos/input.mp4"

默认输出到 outputs/sr-l40s-comparison-20261220/。可通过 --output-path 指定其他位置。

首次运行构建 LightX2V CUDA 镜像；模型权重写入共享 Volume，后续复用。
