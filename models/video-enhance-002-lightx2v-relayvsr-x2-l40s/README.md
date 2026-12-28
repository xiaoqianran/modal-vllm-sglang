# LightX2V RelayVSR X2 - L40S

独立 Modal 推理入口，使用 LightX2V 官方 RelayVSR X2 实现，BF16、单张 L40S，默认 2× 视频超分。

- GPU：NVIDIA L40S 48 GB
- Backend：LightX2V
- Model：lightx2v/RelayVSR_X2
- Weight cache：共享 model-store Volume，/sr-models/relayvsr-x2/
- Output：4K（输入 1080p 时），保留源视频帧率及音轨
- Runtime：Modal SDK 1.7.1

运行：

    .venv/Scripts/modal.exe run --profile zhangchenzer models/video-enhance-002-lightx2v-relayvsr-x2-l40s/app.py --input-path "D:/videos/input.mp4"

默认输出文件名为 relayvsr-x2-c{clip_len}-q{queue_size}.mp4，位于 outputs/sr-l40s-comparison-20261220/。可通过 --output-path 指定其他位置。

首次运行构建 LightX2V CUDA 镜像；模型权重写入共享 Volume，后续复用。

可复现实验参数：

- --clip-len：默认 16；本次 24/32 未获得速度收益。
- --queue-size：默认 16；仅控制异步视频编码队列，不直接增加 GPU 批次。
- --encoder-threads：默认 16。

例如：

    .venv/Scripts/modal.exe run --profile zhangchenzer models/video-enhance-002-lightx2v-relayvsr-x2-l40s/app.py --input-path "D:/videos/input.mp4" --clip-len 16 --queue-size 16 --encoder-threads 16
\n

本地输出默认不覆盖现有视频、日志或指标；请使用新文件名，或显式传 `--overwrite` 替换已有结果。输入原件始终受保护。
