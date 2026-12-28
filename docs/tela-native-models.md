# Tela 原生模型接入与验收

这个目录说明覆盖独立的 Tela 原生运行入口（不是 vLLM/SGLang Diffusion 的 Python 插件）。
现有统一 Task/Studio 仍由 `model.json` 中声明的能力驱动；以下独立原生入口不创建占位 spec，不会被误显示为可调用的生产服务。

## 固定运行版本

- [Tela v0.5.26](https://github.com/sfumato-ai/tela/releases/tag/v0.5.26)，annotated tag `09dad436be5a47cd850b469d7bef69f2b363a3d1`，源码 commit `653beed99c32d467e848fbab55383c0b1ef86e99`。
- Linux x86_64 CUDA 13.4 release asset：`tela-linux-x86_64-cu134.tar.gz`（504127529 bytes；SHA-256 `72379e49013b21d967f68a9345c20fce5f6837e4ef264fb8cfe7caaa52f07195`）。
- 使用 [固定版本 CLI 文档](https://github.com/sfumato-ai/tela/blob/v0.5.26/docs/cli.md) 而不是 main 分支的最新说明作为运行契约。
- Tela 发布包包含 Ada / Blackwell 等内核；L40S、RTX PRO 6000 作为这批候选 GPU，不宣称已经实测。
- `model-store` V2 共享已有权重；新增入口使用单独 CPU 准备任务检查/下载权重；016 必须先显式准备，其他入口可先调其准备函数再生成。GPU 执行不联网补权重或切换模型。010 原有入口保留原准备流程。
- Ideogram 权重需要先满足 Hugging Face 仓库访问要求。Tela [许可证](https://github.com/sfumato-ai/tela/blob/v0.5.26/LICENSE) 对托管推理等用途另有条件；此批仅为个人实验入口。

## 新增入口

| 编号 | 独立入口 | 用途 |
| --- | --- | --- |
| video-002 | [MiniMax H3 Tela](../models/video-002-minimax-h3-tela/) | 保留既有图像/视频服务，独立实验高级生成与优化 |
| image-004 | [Ideogram 4.6 Dev](../models/image-004-ideogram-4.6-dev-tela/) | 生图、多参考编辑、蒙版编辑 |
| video-enhance-004 | [TaoMate-RefVSR](../models/video-enhance-004-taomate-refvsr-tela/) | H3 引导式潜空间视频细化与超分；不是普通像素超分 |
| video-enhance-001 | [SeedVR2 3B INT8](../models/video-enhance-001-seedvr2-3b-int8-tela/) | 视频像素超分，和同编号 7B BF16 同家族编号、独立 checkpoint/入口（旧 018） |
| video-003 | [Viggle Remake](../models/video-003-viggle-remake-tela/) | 参考引导视频重制 |

每个入口的 README 记录准确的准备/执行命令、支持的输入以及对应的局限。先验收独立原生路径，不将实验性算法作为已有模型的默认设置。

## video-002 的可选高级能力（旧 010）

- `--operation`：续写 `extend`、配音 `dub`、故事板 `shots`、局部编辑 `inpaint`、人脸细化 `facefix`、无视频解码器的 `pi-h3`、固定四步 Ref2VA 生视频实验 `anyflow2`（尚未进行 GPU 验收）。
- `--plato 2b|4b|8b`：官方公开投影键配对应 Qwen3-VL Instruct donor。不同权重不能随意混用。
- `--step-cache tea|liteca` 与 `--spectral on|speed` 保持独立，避免 Tela 自动关闭后误报优化有效。LiteCa 要求适用的多步 Euler 采样，非默认六步生图设置。
- `--spark`、`--attention fp8|int8|fp4`、Blackwell `--dit nvfp4|nvfp4a8`、`--image-vae ostris` 均是显式试验选项。Attention precision 不是另一个独立 SageAttention 开关。
- 保留已有服务器生成默认。高级路径单独运行，后续分别测量加载、推理和端到端品质，不将多个优化一次叠加后声称单项提升。

## 验收顺序

1. 检查固定版本源码与发布资产，离线运行参数、命令构造、路径、输出校验及 Modal 本地注册测试。
2. CPU 检查共享 Volume 和权重清单，必要下载需要明确的仓库授权。
3. 分别以小输入在指定 GPU 执行一条真实生成，记录模型加载、实际推理、输出尺寸/帧数/音轨、显存和输出校验；执行完释放 GPU。
4. 仅在真实烟测后将稳定能力接入统一 Task/Studio。TaoMate、Viggle、视频续写与配音使用明确的源媒体、参考图等输入，不能伪装成普通 t2i 或 v2v。

上游基准用于选择实验方向，不能代替本仓库端到端质量或速度结果。当前不承诺本轮未验证的显存、生成速度或质量。

## 本轮真实验收：018 SeedVR2 3B INT8

2026-12-25，源代码 commit `6ce3604`；实际 Modal L40S（46068 MiB，driver 620.70.10），Tela v0.5.26。使用 FFmpeg 生成的合成色块/测试图案和静音 AAC 轨，非用户真实视频。输入 SHA-256 `4d6f92d87f82894c23cc666d88eaf428ae680d9bc8575e26a6c35bda3be0ce2a`。

| 指标 | 实测 |
| --- | --- |
| 输入 → 输出 | 320×192 → 640×384，22 → 22帧，24 → 24fps，1 → 1音轨 |
| CPU 首次准备 | 34.080s，下载 3,959,584,518 B（固定 HF LFS SHA 已校验） |
| GPU SDK 调用 | 9.087s |
| Tela 渲染 wall（含加载等） | 5.448s |
| Tela 内部 | load 1.61s，encode 0.94s，DiT 0.19s，VAE 1.63s，total 4.42s |
| 显存 | nvidia-smi 采样峰值 4043 MiB（11 次采样）；Tela 自报 4.05GiB |
| 输出 | 333610 B，SHA-256 `ce3fc068cdcf3cf6a370073ef7696855fd75af79b82b067bae3e0e04c00f62f0` |

本地 readback SHA 与云端回执相同；独立 FFprobe 确认 H.264 22 帧和 AAC 音轨。原生渲染、首次 CPU 下载与完整 SDK 调用是不同口径，不应加作纯模型推理时间。首次创建 App 因 Windows GBK 输出编码失败，已明确停止且未分配容器；修正 `PYTHONUTF8=1`、`PYTHONIOENCODING=utf-8` 后成功。成功 App 已停止，owned 和 account-wide 容器列表均为空，输出/日志/回执保留于共享卷；未新建临时 Volume。

此结果证明短片路径真实可用，不证明长时 1080p/4K 速度、质量、音画同步或其他新增模型成功。

## 本轮真实验收：017 TaoMate-RefVSR

2026-12-25，源代码 `6ce3604`；同型 L40S（46068 MiB）。FFmpeg 生成 22 帧测试图案和静音 AAC，放大的首帧作为参考图，明确提示词；源 SHA-256 `43b88958d4007c31fbf4d95b49ec2cec43e3ecf07e6dbc0c01a905711d0b2aad`，参考图 SHA-256 `0a0c4336c7dedb5e43e5981c88b24f7bdb5b03f734cc78c0be7eb6c34652de28`。

| 指标 | 实测 |
| --- | --- |
| 输入 → 输出 | 864×480 → 1728×960，22 → 22帧，24 → 24fps，1 → 1音轨 |
| CPU 首次准备 | 109.422s；4 份 H3 共享权重校验后复用；下载两份 TaoMate 权重共 3,863,198,944 B |
| GPU SDK 调用 | 31.389s |
| Tela 渲染 wall（含加载等） | 27.820s |
| Tela 内部 | encode 11.25s，DiT 3.64s，VAE 1.53s，total 25.48s；引擎 ready 7.8s |
| 显存 | nvidia-smi 采样峰值 24459 MiB（53 次采样）；Tela 自报 23.89GiB |
| 输出 | 544302 B，SHA-256 `6dd7fd2318111ed856994cfb4324067fc19a88907bfb776f573d2bcfd4e4cdea` |

实际 Tela 日志确认自动识别 TaoMate 潜空间上采样器（denoise=0.5、steps=2），内部将 864×480 补至 896×512、潜空间升至 1792×1024 后裁回 1728×960。实际应用已停止，owned / account-wide 容器列表均为空，源、参考、输出、日志、回执保留在同一共享卷。独立本地 SHA 和 FFprobe 验收通过。

这不是与 011 SeedVR2 3B（旧 018）同条件速度对照（输入尺寸、算法和任务不同）；不能据此比较真实画质。016 gated 权重未下载、019 与 010 高级功能尚未做 GPU 推理。离线合并验收：105 passed、46 subtests passed；本轮两条实际 GPU 烟测已完成。
