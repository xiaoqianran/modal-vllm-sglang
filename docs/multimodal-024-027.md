# 024–027：图像编辑、视频拟音、语音合成

每个模型有独立 Modal 应用。沿用主线的 `run.py`、CPU 权重准备和固定版本缓存；推理时不联网拉权重。024/025 使用已有图像任务与交付链，026/027 使用私有 SDK，既不暴露匿名接口，也不假装是音乐模型。

| 编号 | 接口与资源 | 首版边界 |
|---|---|---|
| 024 [Qwen-Image-2.1](https://huggingface.co/Qwen/Qwen-Image-2.1) | SGLang 1.0.1；RTX PRO 6000；默认 40 步 | 文生图、单参考图编辑；PNG 保留模型输出，不人工补 alpha；透明效果需用真实生成物验收。 |
| 025 [FLUX.3 Image Klein](https://huggingface.co/black-forest-labs/flux-3-image-klein) | SGLang 1.0.1；L40S；原生 BF16、16 步 | 文生图、单参考图编辑；直接输入完整描述，不加载 9B prompt upsampler，不宣称 NVFP4、多参考、掩膜或 2 秒延迟。 |
| 026 [HunyuanVideo-Foley](https://github.com/Tencent-Hunyuan/HunyuanVideo-Foley) | 官方 XL；L40S、us-east；默认 50 步 | 本地独立 MP4 和音效描述 → 48 kHz PCM WAV。起始时间接近零、1–15 秒、最高 1080p/120 fps、16 MiB。没有自动合成带音轨的视频。 |
| 027 [NeuTTS Mini 1](https://huggingface.co/neuphonic/neutts-mini-1) | neutts 2.0.1；4 个 CPU，无 GPU | EN/ZH/JA/DE/ES/FR/IT/KO/PT 九种预置音。文字 → 24 kHz 单声道 PCM WAV。不做克隆、流式、词级时间戳。 |

**权重与许可。** 模型 ID、提交哈希、文件白名单、必要依赖见各 `model.json`。024 是 Qwen Research License；025 是 FLUX Kommunity License；026 使用 Tencent Hunyuan Community License（注意 EU、UK、韩国地域限制，部署位置不能替代对用途和用户所在地的检查）；027 权重是 NeuTTS Open License 1.1。025/027 需已获授权的 HF 账号，使用 Modal Secret `huggingface-secret` 的 `HF_TOKEN`，只交给 CPU 下载容器。不要提交 token，也不要把代码包许可证视为权重许可证。026 还要准备固定版 SigLIP2 与 CLAP；不用 XXL。

### 先看计划，再付费运行

以下在仓库根目录执行。不同权重清单使用独立缓存目录；建议最多两路准备，避免共享磁盘过载；默认命令只显示计划。`--execute` 使用既有 modal-benchmark 共享卷，`--execute --check-only` 用新 CPU 容器验缓存，不运行推理。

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
