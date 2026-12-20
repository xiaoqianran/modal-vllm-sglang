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

    .venv/Scripts/modal.exe run --profile zhangchenzer models/013-flashvsr-plus-turbo-l40s/app.py --input-path "D:/videos/input.mp4"

默认输出到 outputs/sr-l40s-comparison-20261220/。可通过 --output-path 指定其他位置。

首次运行需要构建 CUDA/PyTorch/FlashAttention 环境并下载模型权重；后续复用镜像和共享 Volume。
