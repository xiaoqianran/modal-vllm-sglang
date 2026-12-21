# L40S 视频超分基准（2026-12-20）

## 测试条件

- GPU：单张 NVIDIA L40S 48 GB
- 输入：同一段 5 秒 1080p、24 FPS 视频，共 120 帧，AAC 音轨
- 输出：3840×2160、24 FPS、120 帧，保留 AAC 音轨
- 精度：BF16
- 每次独立启动 Modal App；未并发占用 GPU

## 结果

| 后端 | 模型 | 渲染耗时 | GPU 调用耗时 | 峰值显存 | 平均 GPU 利用率 |
|---|---|---:|---:|---:|---:|
| LightX2V | RelayVSR X2 | 111.340 s | 116.582 s | 23,962 MiB | 35.50% |
| Native PyTorch | FlashVSR+ Turbo | 161.425 s | 168.310 s | 32,242 MiB | 60.38% |

首次权重准备：
- RelayVSR X2：10,254,931,856 bytes（本次复用已缓存权重）。
- FlashVSR+ Turbo：7,016,472,997 bytes（首次下载，约 24.682 s）。

## 输出验证

两路输出均经 ffprobe 验证：
- 3840×2160
- 24/1 FPS
- 120 帧
- 5.0 秒
- AAC 音轨存在

## 统一编码后的结构相似度参考

将两路输出统一重编码为 H.264 CRF18，再与同一份输入经 Lanczos 2× 放大的结果比较：

| 后端 | SSIM All | SSIM Y |
|---|---:|---:|
| RelayVSR X2 | 0.962888 | 0.950084 |
| FlashVSR+ Turbo | 0.866292 | 0.808147 |

SSIM 只衡量与插值基线的结构相似度，不是感知画质真值；生成式细节重建可能降低 SSIM。该指标不能单独用于判定模型视觉质量。

## 视觉观察

抽查同一时间点的人物面部、头发和服装细节：
- RelayVSR X2 的纹理和边缘更锐利，整体更接近原始画面结构。
- FlashVSR+ Turbo 的观感更平滑，细微纹理较弱，画面结构变化更大。
- 单帧观察不能代表时序稳定性；仍需对完整视频进行闪烁、运动连续性和面部身份稳定性评估。

## 结论

本轮素材与硬件条件下，RelayVSR X2 比 FlashVSR+ Turbo 快约 31%，峰值显存低约 8.1 GiB，且对插值基线的 SSIM 更高。建议将 RelayVSR X2 作为当前 1080p→4K 默认候选；FlashVSR+ Turbo 保留为生成式增强实验路线。

## 可复现产物

原始视频、模型输出、运行日志、ffprobe JSON、指标 JSON 和抽帧对照保存在本机：

outputs/sr-l40s-comparison-20261220/

这些媒体文件未提交到 Git，以避免将测试视频和大体积二进制产物混入源码仓库。

## GPU 资源回收

两次测试 App 均已停止；测试结束后 Modal 容器列表为空。

## 显存换速度优化实验

同一份 5 秒 1080p、24 FPS、120 帧素材；单张 L40S；各组独立 Modal App，顺序运行。

### FlashVSR+ Turbo

| 配置 | 渲染耗时 | 峰值显存 | 平均 GPU 利用率 | 结果 |
|---|---:|---:|---:|---|
| decode_every=28, TinyDecoder=auto（原基线） | 161.425 s | 32,242 MiB | 60.38% | 成功 |
| decode_every=56, TinyDecoder=auto, KV 常驻 GPU | 156.172 s | 32,241 MiB | 61.89% | 成功，约快 3.3% |
| decode_every=56, TinyDecoder=parallel, KV 常驻 GPU | OOM | 约 38.99 GiB 已分配 | — | 失败 |
| decode_every=28, TinyDecoder=parallel, KV 常驻 GPU | OOM | 约 38.99 GiB 已分配 | — | 失败 |

并行 TinyDecoder 在 4K 输出上需要额外分配约 31.88 GiB，L40S 当时仅剩约 5.44 GiB，不能使用。将 decode_every 从 28 提高到 56，未明显降低或提高峰值显存，速度提升约 3.3%，不足以证明是稳定收益。

本次输入经时间压缩后仅约 32 个 padded latents，因此 decode_every=56 与 84 都会落在同一个最终解码段；本轮 5 秒素材无法有效区分 56 和 84，不重复花费 GPU 测试。

### LightX2V RelayVSR X2

| 配置 | 渲染耗时 | 峰值显存 | 平均 GPU 利用率 | 结果 |
|---|---:|---:|---:|---|
| clip_len=16, queue_size=16（原基线） | 111.340 s | 23,962 MiB | 35.50% | 成功 |
| clip_len=24, queue_size=32 | 129.099 s | 23,839 MiB | 29.90% | 成功，慢约 15.9% |
| clip_len=32, queue_size=64 | 122.204 s | 23,825 MiB | 31.51% | 成功，慢约 9.8% |

扩大 clip_len 和编码队列没有提高 GPU 显存占用；queue_size 管理的是异步编码队列，不是 GPU 推理批次。更大的 clip_len 还触发新的 torch.compile 编译工作，导致本次短片冷运行耗时增加。

### 结论与默认参数

- FlashVSR+：保留 decode_every=28、TinyDecoder auto、KV Cache auto。parallel 不适合当前 L40S 4K 路径；56 的约 3.3% 差异暂不作为默认优化。
- RelayVSR：保留 clip_len=16、queue_size=16、encoder_threads=16。不提高 clip_len/queue_size。
- 不人为占满显存。当前两条模型路径的瓶颈不等于空闲显存；需要用更长视频评测持续吞吐、CUDA Graph/编译缓存、解码流水线，而不是盲目扩大批次。
- FlashVSR+ app 默认 KV Cache 策略保持 auto；本轮显式传入 never 仅用于对照实验。
