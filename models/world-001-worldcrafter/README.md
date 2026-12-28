# 029 WorldCrafter（学术研究候选）

[官方源码](https://github.com/TencentARC/WorldCrafter) · [Base](https://huggingface.co/TencentARC/WorldCrafter-Base) · [Fast](https://huggingface.co/TencentARC/WorldCrafter-Fast)

**仅限学术研究。** 上游代码与权重许可不允许商业或生产用途。请先阅读官方 LICENSE。这里不部署常驻服务，不进入通用分镜服务目录，不复制上游代码或权重。

| 版本 | 下载规模（约，十进制 GB） | 原生采样 |
|---|---:|---|
| Base | 59.47 + 25.73 共享 = 85.20 | 默认 50 步，CFG 5 |
| Fast | 147.2（含 25.73 共享） | I2V 每段 6 步，T2V 首段 12 步后每段 6 步 |

Fast 使用官方 DMD 双噪声区间与无损 BF16 resident branch 压缩，不等于小模型或 INT8。Base/Fast 都由原生 WorldCrafter PyTorch/Diffusers/RepEncoder 完成，不依赖 vLLM、SGLang、LightX2V，也不强制 FlashAttention 3。

三份精确 HF 文件清单分别缓存 Base、Fast 专有文件和两者共用组件；Modal Benchmark 1.5.3+ 下载与校验缓存，GPU 仅用符号链接组装本地模型视图，无额外权重复制。固定上游源码及权重 revision，采用上游 uv 锁（Python 3.11、Torch 2.10.0+cu128、Triton 3.6.0），默认原生 attention。单卡 RTX PRO 6000 是首测目标，允许显式改用 B200（不使用 B200+，避免当前 CUDA 12.8 栈调度到 B300）。**2026-12-28：Base/Fast 均完成单 PRO 6000 真实 GPU 验收（显存峰值分别 53,019 / 73,841 MiB，原生 CLI 总耗时 613.633 / 291.668 秒）。Fast 首次离线 LoRA 文件名错误已修复，并在另行批准的单次重测中证实通过。** [完整验收记录](VALIDATION-20261228.md)。

## 使用顺序

以下从项目根目录运行，默认只输出计划，不执行云端操作。正式下载前确认 Modal 当前 Profile/Workspace，执行需明确允许云端 CPU 开销。

```powershell
uv run python models/world-001-worldcrafter/download_model.py --variant fast
uv run python models/world-001-worldcrafter/download_model.py --variant base
```

审批后，在目标 Modal profile 中追加 `--execute --academic-research`（缓存检查追加 `--check-only`）。两个版本可以复用已下载的 shared。

先执行 CPU preflight，真实 GPU 生成必须凭通过的 preflight 回执、相同请求与缓存指纹：

```powershell
uv run python models/world-001-worldcrafter/acceptance.py --phase preflight --variant fast --mode t2v --prompt "A quiet garden with stone paths and a pond" --actions "forward1x2" --chunks 2 --run-id wc-fast-preflight --output outputs/wc/preflight.json --profile YOUR_PROFILE --workspace YOUR_WORKSPACE
```

审批后追加 `--execute --academic-research`。保留相同参数，用 `--phase gpu --preflight outputs/wc/preflight.json --run-id wc-fast-001 --output outputs/wc/result.json`，另行批准一次 GPU 生成，再追加上述执行开关。I2V 改为 `--mode i2v --image PATH.png`。显式指定 `--gpu B200` 时，CPU 与 GPU 两阶段均应一致。

首版固定原生 640×384、16 fps、每段 33 帧、1–8 段；例如 Fast 2 段 66 帧约 4.125 秒；Base 按官方输出契约裁尾到 4n+1，2 段为 65 帧约 4.063 秒。动作可用 `forward1x2`、`yaw_left30`、`right1`，动作次数之和必须等于 chunks。禁用隐式自动字幕和重力校准以避免额外下载；后续可扩展更复杂的原生轨迹。输出为核验后的 MP4、原生 JSON、camera.npy 和回执（实际显卡、运行耗时与 1 秒采样显存峰值）。上游 Web Demo 不接入本次研究；如确有交互研究需求，可另行使用官方本地 Demo，不建立公开服务。

GPU 作业不自动重试、不预热、不常驻；执行使用一次性容器和有界 App 生命周期。实际 GPU 验收后仍需独立核对 Modal App 与容器已退出。CPU preflight 不加载大权重到 GPU，只核对缓存、依赖版本、官方动作转换，并在 CPU 读取实际 LoRA 验证离线文件名。Diffusers 0.37 的两处原生 LoRA 加载调用显式固定文件名且保持 local_files_only=True；镜像构建时仅对固定源码精确替换，回执绑定该兼容补丁。Base 与 Fast 均已通过单 Blackwell PRO 6000 GPU 生成；Fast 双分支 resident 在报告中确认位级重构完全一致。
