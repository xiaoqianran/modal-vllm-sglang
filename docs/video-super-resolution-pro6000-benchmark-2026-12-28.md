# PRO 6000 RelayVSR X4 双引擎基准（2026-12-28）

本次是一次有界 A/B 实验，不是生产默认配置，也没有部署长期 GPU 服务。实现与原始提交单独归档于 [benchmark/relayvsr-ab-1228](https://github.com/xiaoqianran/modal-vllm-sglang/tree/benchmark/relayvsr-ab-1228)，[固定版本 2a85006](https://github.com/xiaoqianran/modal-vllm-sglang/tree/2a850068fac359d4fc6604a7dca86f3499ecc452)。

## 内容验收纠正

**十国自然风光成片未通过验收。** Dot 云端实际拉取后核对各源片第 62 帧，10 个源片在该抽查帧均不符合自然风光要求（0/10），多为室内人物、体育或街道内容。单帧抽查不代表全片逐帧评估，但已足以否定自然风光成片验收成功的结论。源片技术生成 10/10、两路超分技术输出 20/20 有效，以下实测仅用于同源视频性能基准，不是合格的十国风光成片。后续同种子单片复验已定位关键编码器契约问题，详见下节。

## 源片语义故障：单片受控复验

首次十片实验误用了 Ref2VA 适配组合。改用 FL2VA 纯文本生成仍然失败，进一步发现文本条件编码器不符合 MiniMax H3 的契约：H3 要求第 50 层未经最终归一化的隐藏状态，而 Tela 常规编码器会运行实际可见的全部层；原缓存是完整的 64 层 BF16 Qwen3-VL，不能直接替代 H3 专用 50 层编码器。

复用原缓存并按官方 [Comfy-Org/MiniMax-H3@7361244](https://huggingface.co/Comfy-Org/MiniMax-H3/tree/7361244d1a5a44bb6d1b3e72b9b2fe3d7bba968e) 契约构造 50 层视图，902 个张量（层 0–49，不含最终 norm），逐张量匹配官方形状、数据类型和字节布局；完整官方文件等价字节流 51,506,295,256 B，SHA-256 `600d567f6a9629c8574e8e7041b199bdd9c59a986afa7906910a81919610607d`，不做量化或数值变换。

同一冰岛提示词、seed 31001、FL2VA 文本生成配置与单张 PRO 6000 上的真实对照：

| 项目 | 原 64 层编码器 | 官方等价 50 层编码器 |
|---|---:|---:|
| 初始化 | 143.650 s | 24.744 s |
| 单片推理 | 40.650 s | 39.491 s |
| 函数总耗时 | 187.530 s | 68.069 s |
| 峰值显存 | 26,603 MiB | 26,577 MiB |
| 人工视觉抽查 | 未遵循提示词 | 黑色火山海滩、玄武岩海柱、绿色悬崖与海浪，无人物 |

修正后单片保留 1344×768、124 帧、24 FPS、静音；输出 SHA-256 `f209e43c72808cc87daa6022c6f7fec50d59b9be328f3cfda36d3a16eeaaad60`。两次启动的缓存状态未受控，**不能把初始化耗时差归因于 14 层权重减少**。此单片对照支持编码器契约错误是语义故障的关键原因，但只证明冰岛样片通过视觉抽查，未重跑其余九片或重做原 20 片超分。原十片内容失败和原两引擎性能数据保持不变；新样片不进入原 A/B 统计。

| 独立复验 manifest 路径（相对原 Volume） | SHA-256 |
|---|---|
| `inference/model-results/relayvsr-ab-1228/source-pika-t2va-sample/manifest.json` | `88f6c53fb7c03a75b9bc7dfcd3a1ab231cc74c2bfca462ecb08cbf54784459f1` |
| `inference/model-results/relayvsr-ab-1228/source-pika-t2va-encoder50-sample/manifest.json` | `20e8b4288458ce742b778e1c154a10ac3da6af22a459277dd3913668c1d1d0df` |

64 层对照 App `ap-pqCK2YDd37mJYbDFMgZoIV`，50 层修正 App `ap-NC5WEA9KPwz56RnNyltg3n`；均已停止，账号容器列表为空。实验代码固定归档于 [a741f47（FL2VA 对照）](https://github.com/xiaoqianran/modal-vllm-sglang/commit/a741f47) 和 [7b121c8（50 层契约修正）](https://github.com/xiaoqianran/modal-vllm-sglang/commit/7b121c8)，现归档分支 HEAD [22414af](https://github.com/xiaoqianran/modal-vllm-sglang/tree/22414af1aabf35aa485e6e50bddda6569154edd2)，原十片代码仍固定于 2a85006。本节仅记独立实验，不代表生产入口修复或发布。

## 条件

- 源片：Tela v0.5.26 + Pika H3 Flex Ref2VA，已验证的 pruned INT8 DiT、BF16 文本编码器/LoRA、FP16 视频 VAE；LCM 6 步、CFG 1、固定 seed 31001–31010。并非 BF16 源片生成；两路超分才同为 BF16。
- 源片提示词指定 10 国自然景观（冰岛、日本、瑞士、新西兰、挪威、智利、纳米比亚、加拿大、印度尼西亚、美国）；实际输出未满足该内容要求。10 个源文件均原生 1344×768、124 帧、24 FPS、5.166667 秒、静音 H.264 CRF12。
- 两路使用相同十个源文件及同一 RelayVSR 原始 X4 权重 [kopper/RelayVSR@751954d](https://huggingface.co/kopper/RelayVSR/tree/751954dc8adf34aa1d636a39fc548b9089703c85)，BF16 Wan、FP32 Flash；Tela 834 个张量仅重命名和去除单维形状，原 tensor payload SHA-256 不变。两路 seed 42，不保证不同引擎的随机数/内核完全一致。
- 原生 X4 5376×3072，统一 H.264 CRF0 yuv420p ultrafast 中间视频（相对 YUV420 表示无损）；中心裁 5376×3024（16:9），Lanczos 缩至 3840×2160，H.264 CRF18 fast yuv420p。无先插值至1080p再超分。
- 各路实际 GPU：单张 NVIDIA RTX PRO 6000 Blackwell Server Edition（97,887 MiB，驱动 620.70.10）；Modal SDK 1.7.1，独立容器并行对照，不宣称同一物理 GPU。
- Tela v0.6.1 cu134（归档 [runner](https://github.com/xiaoqianran/modal-vllm-sglang/blob/2a850068fac359d4fc6604a7dca86f3499ecc452/experiments/relayvsr_ab_tela.py)）；LightX2V 源码 a013679eae617b47e5db207b253d8f018297e172、PyTorch 2.11.0+cu130（[runner](https://github.com/xiaoqianran/modal-vllm-sglang/blob/2a850068fac359d4fc6604a7dca86f3499ecc452/models/012-lightx2v-relayvsr-x2-l40s/relayvsr_x4_ab.py)）。
- 模型源 SHA-256：Wan `638acb6a27c17ba87b2e66a1770f17e61a99ad87cfff6fa3d3e05c2d57f2eb98`；Flash `7b8b8c99275fd5c4501b0589cc7b4c4506456a5df83160ef4e207e147b30f714`。Tela 重封装原 tensor payload SHA-256 `b28169bd7501f7411a7db1f29c7ed8531fe2b27b8b3674eb2108bb8e72fdaaf8`。

## 实测

| 指标 | Pika H3 源片 | Tela RelayVSR X4 | LightX2V RelayVSR X4 |
|---|---:|---:|---:|
| 技术输出验证片数（非内容验收） | 10/10 | 10/10 | 10/10 |
| 首片单次生成/原生渲染 | 41.698 s | 12.861 s | 40.335 s |
| 热片第 2–10 片中位 | 41.234 s | **12.951 s** | 18.373 s |
| 全部 10 片渲染合计 | 413.596 s | 129.155 s | 205.689 s |
| 4K 后处理/编码中位（10片） | — | 7.983 s | 8.411 s |
| 函数内部批次 wall | 509.444 s | 154.940 s | 491.661 s |
| App 创建至停止 wall | 530 s | 184 s | 518 s |
| nvidia-smi 峰值显存 | 26,604 MiB | 22,516 MiB | 37,459 MiB |
| 最终视频字节总量 | 81,775,192 | 208,299,085 | 207,193,603 |
| GPU-only 按 App wall 粗估 | $0.499 | $0.173 | $0.488 |

计时边界：

- 源片函数进入至服务器 ready 65.305 s，单片时间含请求、取回及本地检查，批次 wall 至服务器退出、最终 manifest 提交前。
- Tela 单一原生进程 `--guides`，首片含启动阶段 21.742 s，最后原生片于 CLI 启动后 138.037 s 完成；全部 30 层常驻（streamed_blocks=0/30），CUDA Graph 因 dynamic layout 未启用。DiT / Flash 解码中位分别 5.584 / 6.988 s，resize 与下一片原生推理重叠。函数内部批次 wall 不含前置源文件验签；单次本地 Modal CLI 调用总 195.005 s。
- LightX2V 模型常驻初始化 26.835 s（权重及源校验之后），首片含首次延迟编译，后续复用 runner；配置 use_compile=true、warmup=false、clip_len=16、queue_size=8、CPU offload=false。函数内部批次 wall 含权重和源验证、模型启动、各片顺序渲染/探针/4K编码/哈希/提交及 runner 关闭，最终 manifest 提交前。
- 本次热片中位 Tela / LightX2V = 12.951 / 18.373 s，观察到约 **1.42 倍**原生处理速度差，峰值显存少 14,943 MiB（约 14.59 GiB）。两路的批次计时边界、编译、后处理重叠、GPU 物理容器均不同，不能把批次 wall 比值当作纯引擎加速比。
- 费用按 [Modal 公示价格](https://modal.com/pricing) RTX PRO 6000 $0.000942/s × App 生命周期 wall 的 GPU-only 粗估，合计约 $1.16；非实际 GPU 计费秒数或账单，CPU、内存、权重准备、存储、网络费用另计。

## 验收证据与释放

全部最终视频保持124帧、24 FPS、静音，分别通过输出探针及 manifest 的尺寸、字节数和 SHA-256 校验。以下均为现有 Modal model-store V2 中的私有实验产物，不将媒体或权重提交 Git。

| manifest 路径（相对 Volume） | SHA-256 |
|---|---|
| `inference/model-results/relayvsr-ab-1228/source/manifest.json` | `631a9c662cbb051629a735f43eab862b446b804ca70ba32098a8a9911c15eaca` |
| `inference/model-results/relayvsr-ab-1228/tela/manifest.json` | `5d29fd3b677f25a85ecfcc6b0a38d66005a68f85169440d2198281408dbeceb2` |
| `inference/model-results/relayvsr-ab-1228/lightx2v/manifest.json` | `2d104664942369c5a0cc95ed87575bfaea0580fc5b97f395b246eb4345436e66` |

三次用户授权短命 GPU App 均独立复核 stopped，各自容器列表为空，账号容器列表亦为空：源 `ap-v1S9PNtiDEmaMH7rqYWIdk`，Tela `ap-96BzCpJekUftLCv1jbNrVs`，LightX2V `ap-zfeLP5yYEoDQOOjR2Ya64j`。无额外 GPU 重试、无长期部署，保留权重缓存和三组视频。

本记录仅证明所列输入和配置的真实工程验收及性能差异。没有对应高清真值或独立视觉质量评测，不能据速度、显存、文件大小或同源权重推断画质优劣；画质对照另行记录。
