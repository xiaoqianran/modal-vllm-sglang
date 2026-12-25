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
| 010 | [MiniMax H3 Tela](../models/010-minimax-h3-tela/) | 保留既有图像/视频服务，独立实验高级生成与优化 |
| 016 | [Ideogram 4.6 Dev](../models/016-ideogram-4.6-dev-tela/) | 生图、多参考编辑、蒙版编辑 |
| 017 | [TaoMate-RefVSR](../models/017-taomate-refvsr-tela/) | H3 引导式潜空间视频细化与超分；不是普通像素超分 |
| 018 | [SeedVR2 3B INT8](../models/018-seedvr2-3b-int8-tela/) | 视频像素超分，独立于已有 011 7B BF16 |
| 019 | [Viggle Remake](../models/019-viggle-remake-tela/) | 参考引导视频重制 |

每个入口的 README 记录准确的准备/执行命令、支持的输入以及对应的局限。先验收独立原生路径，不将实验性算法作为已有模型的默认设置。

## 010 的可选高级能力

- `--operation`：续写 `extend`、配音 `dub`、故事板 `shots`、局部编辑 `inpaint`、人脸细化 `facefix`、无视频解码器的 `pi-h3`。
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
