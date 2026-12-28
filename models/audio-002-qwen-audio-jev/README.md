# Qwen-Audio-3.1-Jev：音频决策

把 WAV 和问题交给模型，拿回结构化结果，不生成音频或自由文本。这里固定使用 [FunAudioLLM/Qwen-Audio-3.1-Jev](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev/tree/b75807fcec42050ab711902df7d75e9ecf4c0f95) 完整版（35B-A3B，不是 Tiny）。权重许可为 **CC BY-NC-SA 4.0，非商业使用**。推理使用 [官方 SDK 0.6.3 的 FunASR/vLLM 路径](https://github.com/QwenAudio/Qwen-Audio-Jev/blob/sdk-v0.6.3/docs/vllm.md)，不是通用 chat、ASR、TTS 或 SGLang-Omni 服务。

| task | criteria | 每条结果的主要字段 |
| --- | --- | --- |
| `choice` | 2–64 个不重复的备选项 | `choice`、每项 `probabilities` |
| `noul` | 可省略，问一个是/否问题 | `noul`（0–1 的模型判断值；不是准确率保证） |
| `score` | 2–10 个从低到高的等级 | `score` 为从 0 开始的等级期望；显式给出 `score_values` 时另返回 `mapped_score` |

**先在本地试输入（不调用 Modal）**。把下面内容存成 `request.json`，旁边放一个 `clip.wav`。如果录音不是单声道 16 kHz PCM16，可先执行 `ffmpeg -i input.m4a -ac 1 -ar 16000 -c:a pcm_s16le clip.wav`。

```json
{"task":"choice","question_id":"scene","question":"Which sound is most prominent?","criteria":["knocking","rain","footsteps","other"],"audio":["clip.wav"]}
```

```sh
uv run python models/audio-002-qwen-audio-jev/client.py request.json
uv run python models/audio-002-qwen-audio-jev/download_model.py
```

第一条验证 WAV 和参数，第二条打印固定版本的下载计划。二者都不会申请 GPU。一个请求可有 1–2 段音频，总时长最多 60 秒；两段可用 `"audio_roles":["reference","comparison"]` 指定顺序。批处理把 1–2 个请求放进一个 JSON 数组，结果与请求一一对应。只接受 JSON 所在目录及子目录中的本地文件，不接收 URL；完整模型不提供流式输入。音频和问题、选项共用 2048 token 上下文；很长的选项可能需要缩短。

**只有准备承担 Modal 费用时才执行以下步骤：**

```sh
uv run python models/audio-002-qwen-audio-jev/download_model.py --execute
uv run python -m modal deploy models/audio-002-qwen-audio-jev/app.py
uv run python models/audio-002-qwen-audio-jev/client.py request.json --execute --output decisions.json
```

1. 首次下载由 CPU worker 完成，固定模型版本、清单和 22 个权重分片。预留原始权重约 65 GiB，加上引擎首次派生的骨干缓存约 64 GiB，另留临时空间；二者共享持久 Volume。已有缓存可用 `download_model.py --check-only --execute` 校验，**也会调用云端 CPU**。
2. 只部署登录工作区内的私有 Modal SDK 方法 `Decision.decide`，不开放 HTTP，不加入 Studio 或图片/视频分镜调度。默认 0 个常驻 GPU，最多一张 RTX PRO 6000（96 GB）。首次推理需加载权重并生成或读取骨干缓存；同一容器后续请求复用引擎。空闲 60 秒后可缩容，下一次冷启动仍需把权重加载到显存。不要让两个部署同时首次写入同一份骨干缓存（[Modal Volume 不支持分布式文件锁](https://modal.com/docs/guide/volumes#concurrent-modification)）。
3. 从 `results[0].answers.scene` 读示例答案。模型给出的概率是对所列候选的比较，建议保留 `other`；不要把最高分当作对真实声源的独立证明。

**验证边界：** 本地可检验请求、客户端、下载计划、Modal 注册和官方 SDK 的输入输出协议；这些不是 GPU 推理验收。不据此承诺云端镜像可用、峰值显存或延迟。正式使用前用一段已知录音做首次冷启动和第二次热请求对照。


## 冷启动实验选项（默认关闭）

部署配置可额外声明以下两个可选字段，不需要修改模型文件或精度。GPU 型号、BF16 reference、2048 上下文及双请求能力保持原样。

- `"decision_load": {"safetensors_load_strategy":"auto"}`（默认）沿用 vLLM 0.19.1 的加载策略。
- `"decision_load": {"safetensors_load_strategy":"eager"}`：逐分片读入 CPU 内存，适合优先验证网络存储读取效率。
- `"decision_load": {"safetensors_load_strategy":"prefetch"}`：8 线程后台预读 page cache，要求配置至少 80 GiB 主机内存（`"memory":81920`），不是保证能装满缓存；需结合 cgroup 内存实际测量。
- `"decision_load": {"threads":2}`：启用 vLLM 多线程加载（2–4 线程）。不要与上面的策略混用；多分片并行可能增大主机内存占用。
- `"decision_profile":true`：仅记录私有 JSON 阶段耗时（输入校验、临时文件与协议准备、引擎调用、输出校验、卷提交），不记录音频、问题、文件路径或凭据。SDK 保持懒加载，首个引擎调用包含真实初始化，不等同于纯推理。vLLM 自身日志分开报告权重加载及引擎 profile。

上述加载选项是 [vLLM 0.19.1](https://docs.vllm.ai/en/v0.19.1/cli/bench/latency/#loadconfig) 的公开参数，但本仓库尚未做对应 A/B 真机对照，不承诺加速。请在同一 GPU、相同 checkpoint、相同样本和资源配置下比较。不要直接启用 FP8/AWQ、TP 或 CPU offload：当前 FunASR Jev 实现明确限制单卡非量化，通用 vLLM 参数不代表该模型支持。
