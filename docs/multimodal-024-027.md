# 024–027：图像编辑、视频拟音、语音合成

每个模型有独立 Modal 应用。沿用主线的 `run.py`、CPU 权重准备和固定版本缓存；推理时不联网拉权重。024/025 使用已有图像任务与交付链，026/027 使用私有 SDK，既不暴露匿名接口，也不假装是音乐模型。

| 编号 | 接口与资源 | 首版边界 |
|---|---|---|
| 024 [Qwen-Image-2.1](https://huggingface.co/Qwen/Qwen-Image-2.1) | SGLang 1.0.1；RTX PRO 6000；默认 40 步 | 文生图、单参考图编辑；PNG 保留模型输出，不人工补 alpha；透明通道通过真实生成物验收。 |
| 025 [FLUX.3 Image Klein](https://huggingface.co/black-forest-labs/flux-3-image-klein) | SGLang 1.0.1；L40S；原生 BF16、16 步 | 文生图、单参考图编辑；直接输入完整描述，不加载 9B prompt upsampler，不宣称 NVFP4、多参考、掩膜或 2 秒延迟。 |
| 026 [HunyuanVideo-Foley](https://github.com/Tencent-Hunyuan/HunyuanVideo-Foley) | 官方 XL；L40S、us-east；默认 50 步 | 本地独立 MP4 和音效描述 → 48 kHz PCM WAV。起始时间接近零、1–15 秒、最高 1080p/120 fps、16 MiB。没有自动合成带音轨的视频。 |
| 027 [NeuTTS Mini 1](https://huggingface.co/neuphonic/neutts-mini-1) | neutts 2.0.1；4 个 CPU，无 GPU | EN/ZH/JA/DE/ES/FR/IT/KO/PT 九种预置音。文字 → 24 kHz 单声道 PCM WAV。不做克隆、流式、词级时间戳。 |

**权重与许可。** 模型 ID、提交哈希、文件白名单、必要依赖见各 `model.json`。024 是 Qwen Research License；025 是 FLUX Kommunity License；026 使用 Tencent Hunyuan Community License（注意 EU、UK、韩国地域限制，部署位置不能替代对用途和用户所在地的检查）；027 权重是 NeuTTS Open License 1.1。025/027 需已获授权的 HF 账号，使用 Modal Secret `huggingface-secret` 的 `HF_TOKEN`，只交给 CPU 下载容器。不要提交 token，也不要把代码包许可证视为权重许可证。026 还要准备固定版 SigLIP2 与 CLAP；不用 XXL。

### 先看计划，再付费运行

以下在仓库根目录执行。modal-benchmark 1.5.3 根据已解析的权重清单自动隔离缓存目录，先复用已经验证的历史 ready 路径；建议最多两路准备，避免共享磁盘过载；默认命令只显示计划。`--execute` 使用既有 modal-benchmark 共享卷，`--execute --check-only` 用新 CPU 容器验缓存，不运行推理。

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
