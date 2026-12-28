# 024–027：图像编辑、视频拟音、语音合成

> 原 032 Qwen vLLM 现归入源码编号 024；原 033 FLUX vLLM、034 FLUX Resident 现归入 025。下方历史实验编号、App ID 和 Task 文件名保持不变；新 CLI 推荐通过家族号和 --profile 选择。

每个模型有独立 Modal 应用。沿用主线的 `run.py`、CPU 权重准备和固定版本缓存；推理时不联网拉权重。024/025 使用已有图像任务与交付链，026/027 使用私有 SDK，既不暴露匿名接口，也不假装是音乐模型。

| 编号 | 接口与资源 | 首版边界 |
|---|---|---|
| 024 [Qwen-Image-2.1](https://huggingface.co/Qwen/Qwen-Image-2.1) | SGLang 1.0.1；RTX PRO 6000；默认 40 步 | 文生图、单参考图编辑；PNG 保留模型输出，不人工补 alpha；透明通道通过真实生成物验收。 |
| 025 [FLUX.3 Image Klein](https://huggingface.co/black-forest-labs/flux-3-image-klein) | SGLang 1.0.1；L40S；原生 BF16、16 步 | 文生图、单参考图编辑；直接输入完整描述，不加载 9B prompt upsampler，不宣称 NVFP4、多参考、掩膜或 2 秒延迟。 |
| 026 [HunyuanVideo-Foley](https://github.com/Tencent-Hunyuan/HunyuanVideo-Foley) | 官方 XL；L40S、us-east；默认 50 步 | 本地独立 MP4 和音效描述 → 48 kHz PCM WAV。起始时间接近零、1–15 秒、最高 1080p/120 fps、16 MiB。没有自动合成带音轨的视频。 |
| 027 [NeuTTS Mini 1](https://huggingface.co/neuphonic/neutts-mini-1) | neutts 2.0.1；4 个 CPU，无 GPU | EN/ZH/JA/DE/ES/FR/IT/KO/PT 九种预置音。文字 → 24 kHz 单声道 PCM WAV。不做克隆、流式、词级时间戳。 |

**权重与许可。** 模型 ID、提交哈希、文件白名单、必要依赖见各 `model.json`。024 是 Qwen Research License；025 是 FLUX Kommunity License；026 使用 Tencent Hunyuan Community License（注意 EU、UK、韩国地域限制，部署位置不能替代对用途和用户所在地的检查）；027 权重是 NeuTTS Open License 1.1。025/027 需已获授权的 HF 账号，使用 Modal Secret `huggingface-secret` 的 `HF_TOKEN`，只交给 CPU 下载容器。不要提交 token，也不要把代码包许可证视为权重许可证。026 还要准备固定版 SigLIP2 与 CLAP；不用 XXL。

### 先看计划，再付费运行

以下在仓库根目录执行。modal-benchmark 根据已解析的权重清单自动隔离缓存目录，先复用已经验证的历史 ready 路径；建议最多两路准备，避免共享磁盘过载；默认命令只显示计划。`--execute` 使用既有 modal-benchmark 共享卷，`--execute --check-only` 用新 CPU 容器验缓存，不运行推理。

```sh
uv run python run.py inspect 024
uv run python run.py download 024
uv run python run.py download 024 --execute
uv run python run.py download 024 --execute --check-only
uv run python run.py deploy 024 --dry-run
```

将 024 换成 025/026/027 即可。确认预算后才去掉部署的 `--dry-run`。四个服务均可缩至零。024/025 使用同一个已固定 digest 的 [SGLang v1.0.1](https://github.com/sgl-project/sglang/releases/tag/v1.0.1) amd64 官方镜像；不依赖仓库为纯语言服务生成的 SGLang 锁。

### 图像验收

```sh
uv run python run.py plan tasks/024-qwen-image-21-smoke.json
uv run python run.py plan tasks/025-flux-3-klein-smoke.json
```

两个示例都是一次生成、一次引用生成物编辑。生成/编辑会计费；模型和编排服务部署完成后，将 `plan` 换成 `run` 登记，使用仓库的 `worker` 推进，领取本地 PNG。验收不只看状态：打开原图与编辑图核对物体、颜色、构图；要验证 Qwen 透明背景，应检查**原始** PNG 的 mode 与 alpha 分布，而不是对任意 RGB 图调用 `convert("RGBA")`。FLUX 不要求透明通道。

### 音频验收

服务已部署后（026 调用会占 GPU；027 始终用 CPU）：

```sh
uv run python tools/native_audio.py 026 --video silent-block.mp4 --text "A wooden block falls and lands with a single dry tap." --output block.wav
uv run python tools/native_audio.py 027 --text "今天是一个晴天。" --language zh --output voice.wav
```

输入自制、无音乐的短片或自行撰写的短句即可。CLI 严格检查 WAV、模型版本和缓存回执，原子写入新文件，并打印秒数、采样率、SHA256。输出路径已存在时拒绝覆盖；不能通过参数选择服务器本地路径或远程视频 URL。长句触发上游 30 秒上限将报错，请拆短句。初版返回音频文件，不把函数成功、HTTP 200 或 WAV 非空当成质量评测。


### 已完成的验收（2026-12-27）

- 024–027 在同一个 Volume 完成 CPU 权重准备，共 77 文件、64.212 GB。每个模型均有独立 ready 回执；024 已验证旧路径复用，无需重复下载。
- 024：RTX PRO 6000、1024²、三次真实 HTTP 200。引擎就绪 51.032 秒；透明首图 55.245 秒、单参考编辑 9.543 秒、普通热图 7.493 秒；峰值显存 42,498 MiB。原始 PNG 保留 RGBA，透明首图 alpha 最小/最大值 0/255、alpha≤5 的像素占 56.30%，编辑后为 79.35%；普通图为有效不透明输出。
- 025：L40S、BF16、1024²、两次真实 HTTP 200，生成及编辑均返回 RGB PNG。引擎就绪 72.043 秒、首图 29.733 秒、编辑 9.981 秒；峰值显存 9,597 MiB。使用原生自动分层卸载，未启用量化或比较其他驻留策略。
- 024/025 的实测覆盖固定引擎、真实缓存校验、客户端和 HTTP 生成/编辑协议；未在该轮实测正式云端工作流调度器和服务交付全链，时延为上述特定输入的单次测量。验收 GPU 容器均在测试结束后释放。
- 026：固定的官方 XL、SigLIP2 和 CLAP 在一张 L40S 成功加载。自制 3 秒木块落地视频返回 2.96 秒单声道 48 kHz PCM16 WAV（284,204 字节），模型加载 20.889 秒，推理 5.994 秒，首调用 33.719 秒，PyTorch 峰值保留显存约 11,470 MiB。这是单次真机链路验收，不是拟音质量、泛化或长期性能结论。
- 027：ARM CPU（4 线程）执行真实的九种预置语言，每种三次，共 27 次；输出均非空，24 kHz 单声道 PCM16，固定 seed 下重复结果逐字节一致，热推理 0.423–0.589 秒，RTF 0.193–0.274。此项为本地 CPU 实测，不代表 Modal CPU 冷启动时延。


## 同一权重，双推理引擎与 FLUX 驻留档

默认仍用 024/025 的 SGLang Diffusion，不修改其镜像、采样配置或自动显存卸载。
新增独立部署清单 032（Qwen vLLM-Omni）、033（FLUX vLLM-Omni）以及
034（FLUX SGLang 全组件驻留）；共用对应旧模型的 `cache_directory`、HF revision、所有组件与 ready 指纹。
各部署有独立 app 和结果服务名，旧任务仍可按原名称执行，切换引擎无需再次下载权重。
vLLM-Omni 使用已有的 0.34.0/vLLM 0.34.0/CUDA 13.0 固定哈希依赖锁。
其 [0.34.0 发布](https://github.com/vllm-project/vllm-omni/releases/tag/v0.34.0)
及 [Qwen-Image-2.1 recipe](https://github.com/vllm-project/vllm-omni/blob/v0.34.0/recipes/Qwen/Qwen-Image-2.1.md)
及 [CUDA 运行时安装说明](https://docs.vllm.ai/projects/vllm-omni/en/v0.34.0/getting_started/installation/gpu/)
与 [FLUX.3 recipe](https://github.com/vllm-project/vllm-omni/blob/v0.34.0/recipes/models/black-forest-labs/flux-3-image-klein.yaml)
确认两者原生 pipeline；不是通用 Diffusers fallback。按官方 CUDA 镜像修复，Torch 保留已锁定的
cuDNN 9.24 Python 依赖，但私有 target 使用官方公开 SHA256 验证的 NVIDIA cuDNN 9.25.1.1
运行库并检查实际加载版本，避免 Qwen 2.1 的 CUDNN_ATTN 像素错误；未改动旧服务的依赖锁。

| 模型 | 默认档 | 可选档 | 条件 |
|---|---|---|---|
| Qwen 024 | `sglang` | `vllm`（032） | RTX PRO 6000，BF16 40 步，CFG=1、原生 PNG RGBA |
| FLUX 025 | `sglang`（自动卸载） | `vllm`（033）、`sglang-resident`（034） | L40S，BF16 16 步，无 CFG/negative prompt，无 PUP |

两个 vLLM 档走同一个已有图片生成/编辑客户端、SDK 和产物校验，均为文生图及单参考编辑。
Qwen 的 PNG 输出保留真实 alpha，编辑路由也不丢掉参考图的 alpha；需要实测透明像素占比，不能仅凭 RGBA 声称透明。
FLUX 的官方 native BF16 包通过根目录 `config.json/model.safetensors/ae.safetensors/text_encoder` 加载，不引入另一套 Diffusers 权重。
官方 recipe 示例用 Chat 编辑，0.34.0 的 Images multipart endpoint 与 native pipeline 的单参考列表契约也匹配；首版统一使用后者。
当前两个 vLLM 档已通过离线接口、依赖锁、模型注册、缓存一致性与真实单 GPU 专项验收，结果见下表。

选择部署档（默认仅计划、无 GPU）：

```sh
uv run python run.py inspect 024 --profile vllm
uv run python run.py inspect 025 --profile vllm
uv run python run.py inspect 025 --profile sglang-resident
uv run python run.py download 024 --profile vllm --check-only
uv run python run.py deploy 025 --profile vllm --dry-run
uv run python run.py plan tasks/032-qwen-image-21-vllm-smoke.json
uv run python run.py plan tasks/033-flux-3-image-klein-vllm-smoke.json
uv run python run.py plan tasks/034-flux-3-image-klein-resident-smoke.json
```

### 双引擎真机对照（2026-12-27）

下表均为各模型指定单卡、同一权重 revision 与 ready 指纹、BF16、1024×1024、
相同采样步数、对应相同提示词和 seed，并使用字节级相同的原始参考 PNG。
验证直接访问各引擎本地 HTTP 接口，未将正式 SDK/RPC、产物上传或镜像构建耗时混入。
vLLM 实际版本为 vLLM/vLLM-Omni 0.34.0、Torch 2.14.0+cu130；模型健康与服务名检查通过。
引擎启动时间以健康就绪为终点；vLLM 默认会完成 dummy warmup/编译，
SGLang 则配置 warmup off。因此应看“引擎启动 + 首图”来比较有用的冷启动等待，
不能把首图一列直接当作整个冷启动。

**Qwen-Image-2.1（RTX PRO 6000，40 步，CFG=1）**

| 已测指标 | 024 SGLang | 032 vLLM-Omni |
|---|---:|---:|
| 引擎启动 | 51.032 s | 81.048 s |
| 透明首图 | 55.245 s | 10.031 s |
| 启动 + 首图 | 106.277 s | 91.079 s |
| 单参考编辑 | 9.543 s | 17.587 s |
| 普通热图 | 7.493 s | 8.393 s |
| 采样峰值显存 | 42,498 MiB | 41,065 MiB |

032 返回真实 1024² RGBA PNG，首图与编辑的透明比例（alpha≤5）
分别为 56.364% 和 79.347%，两张图的 alpha 范围均为 0–255；
普通图 alpha 范围 252–255，无 alpha≤5 的像素。与 024 相同请求的
前景遮罩（alpha>5）交并比（IoU）分别为 **99.829%、99.970%、100%**，
RGB 像素平均绝对误差（0–255 色阶）分别约 1.025、1.718、2.138。
图像结果高度接近，但并非逐像素或 PNG 字节相同。这不是通用质量评分。

032 本次 GPU 函数执行 120.033 s（含验证与清理，非账单计费数）。
冷启动到首张可用图，vLLM 比本次 SGLang 样本少 15.198 s；
已热的编辑与普通图仍是 SGLang 更快。**默认保持 024**，一次性文生图偏重冷启动时可尝试 032。

**FLUX.3 Image Klein（L40S，16 步，无 CFG）**

| 已测指标 | 025 SGLang Auto | 034 SGLang Resident | 033 vLLM-Omni |
|---|---:|---:|---:|
| 引擎启动 | 72.043 s | 87.053 s | 156.067 s |
| 首图 | 29.733 s | 36.786 s | 9.408 s |
| 启动 + 首图 | 101.776 s | 123.839 s | 165.475 s |
| 单参考编辑 | 9.981 s | 9.073 s | 8.597 s |
| 同提示词重复热图 | 未测 | 3.731 / 3.742 / 3.773 s | 3.708 / 3.721 / 3.733 s |
| 热图中位数 | 未测 | 3.742 s | 3.721 s |
| 采样峰值显存 | 9,597 MiB | 24,338 MiB | 22,138 MiB |

034 唯一新增 `--component-residency all=resident`，没有量化、改步数或换模型。
025 与 034 的同输入生成、编辑 PNG SHA256 一致。
033 实际输出 5 张符合尺寸的 RGB PNG，重复热图与自身首图的 SHA256 一致；
与 034 的同输入生成和编辑 RGB MAE 分别约为 0.448、0.346（0–255 色阶），
结果接近但跨引擎文件字节不同。033 本次 GPU 函数运行 186.509 s。

034 和 033 重复热图均可能命中文本条件缓存，热图中位数差仅约 0.021 s，
不能把它与 Auto 首图相比，也不应由单个提示词推断普遍倍率。
**保持 025 Auto 为默认**：少量调用、低显存有优势；需要批量热推理且有足够显存时优先试 034，
冷启动比本次 033 更短；033 是真实可用的替代引擎，热编辑稍快、峰值显存略低，但本次冷启动较长。

**缓存与资源证据**

- 024/032 共用 HF revision `d26bb61231c349cf6b7896fa83353113880e1ba3`，
  ready 指纹 `6a7a10ff7608c9cc9b3a1fdf76b22cc5c16b8e2422514091fd977a3379e33878`；
  编辑参考 SHA256 `8390954981225a1c40170670f1bfe6355d2fe5630e396eba77b3b46f607c5569`。
- 025/033/034 共用 HF revision `3b767ff9b5261d71645e2ec49d87d298d955238d`，
  ready 指纹 `e0aa57a88303cde74bed87d165453a5cc7d3ccc18fcaa2e4f1506ace68cac4ab`；
  编辑参考 SHA256 `77063e3b1663233059148df753c9e379f71f421a1e000ba106a03cb5f0de96a9`。
- 032 临时 Modal app `ap-lS0jjJKHtBML3XZhD2NhYM`、033 临时 app `ap-o7CJlu1IR6My70hWwvdYq0`：
  均已停止（tasks 0，containers 空），无自动重试或重复权重下载。其他 SGLang 档验收资源也已释放。
- 验收为固定输入与单轮独立容器，不代表生产部署、全链路交付、并发或长期任务稳定性。
  已保留原始回执与图片证据，未将用户本地路径、权重、私有数据或生成图片纳入仓库。

### 公平速度对照

`tools.compare_image_profiles` 默认仅打印确定的计划（选中的 GPU app 数、生成次数、图片尺寸、步骤、参考哈希与请求）。
两个引擎使用相同精度、硬件、seed、提示词、参考文件和画布；Qwen 为透明首图、编辑、普通热图；FLUX 为首图、编辑、三次同提示词热图。
可只测一个新引擎，避免重复占用已测的 GPU。

```sh
uv run python -m tools.compare_image_profiles 024 --engine vllm
uv run python -m tools.compare_image_profiles 025 --sglang-profile sglang-resident
# --reference 指定上次实测的原始PNG，保证字节SHA一致（默认本地绘制可能因PNG编码器版本而不同）
uv run python -m tools.compare_image_profiles 025 --engine vllm --reference previous-reference.png
```

确认云资源预算后才添加 `--execute --output <新目录>`。
每档唯一短期 app、一张 GPU、计划 600 秒上限，超时取消、不重复提交、不部署生产、不自动重下权重。
报告区分引擎就绪、首次与热请求的 SDK 往返时延、采样峰值显存和文件 SHA，保留未修改的 PNG。
本工具为正式 SDK/产物链计时，包含 RPC 与交付开销；此前直连本机 HTTP 的真机基线必须用相同计时边界重测或对比，
不能直接把两种时延当成精确引擎速度倍率。
