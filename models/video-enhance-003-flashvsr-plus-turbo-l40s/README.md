# FlashVSR+ Turbo Native - L40S

独立 Modal 推理入口，不依赖 Tela，使用 FlashVSR+ 官方 Native PyTorch 流程和 Turbo 模式。

- GPU：NVIDIA L40S 48 GB
- Backend：Native PyTorch
- Precision：BF16
- Attention：Triton block-sparse
- Model：ruchangyao/FlashVSR_plus Turbo checkpoints
- Weight cache：共享 model-store Volume，/sr-models/flashvsr-plus/
- 4K 输出：内部生成 3840×2176，再裁切到 3840×2160
- 保留源视频帧率及音轨

运行：

    .venv/Scripts/modal.exe run --profile zhangchenzer models/video-enhance-003-flashvsr-plus-turbo-l40s/app.py --input-path "D:/videos/input.mp4"

默认输出文件名为 flashvsr-plus-turbo-d{decode_every}-{decoder_parallel_mode}.mp4，位于 outputs/sr-l40s-comparison-20261220/。可通过 --output-path 指定其他位置。

首次运行需要构建 CUDA/PyTorch/FlashAttention 环境并下载模型权重；后续复用镜像和共享 Volume。

可复现实验参数（默认值保持生产安全策略）：

- --decode-every 28|56|84：必须为 4 的倍数；较大值减少解码分段，但可能增加峰值显存。
- --decoder-parallel-mode auto|serial|parallel：默认 auto；4K L40S 上 parallel 已实测 OOM，不建议启用。
- --cache-offload-mode auto|never|always：默认 auto；仅基准对照时使用 never/always。

例如：

    .venv/Scripts/modal.exe run --profile zhangchenzer models/video-enhance-003-flashvsr-plus-turbo-l40s/app.py --input-path "D:/videos/input.mp4" --decode-every 56 --decoder-parallel-mode auto --cache-offload-mode auto
\n

本地输出默认不覆盖现有视频、日志或指标；请使用新文件名，或显式传 `--overwrite` 替换已有结果。输入原件始终受保护。
