# ACE Music V1 Flash

独立音频插件，复用现有 Modal SDK 调度、结果校验及本地下载，不新增公开 HTTP 服务。

- 模型：[ACE-Music/ACE-Music-V1-Flash](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash)，使用模型卡所列许可证。
- 官方运行时：v0.3.2，PyTorch + vLLM，BF16，L40S（单卡），关闭 DSpark。
- 输入：prompt、lyrics（可选）、duration（秒，1–600）、seed、abc（可选）。
- 输出：FLAC，交付到现有 outputs 目录。暂不支持 Studio 播放、Hugging Face 归档或混音渲染。

在仓库根目录执行：

```powershell
uv run python run.py plan tasks/038-ace-music-demo.json
uv run python models/music-001-ace-music-v1-flash/download_model.py
```

以上为离线计划与下载预览。确认 Modal 账户与预算后，按项目现有流程准备模型、注册任务并启动仅处理该任务的 worker：

```powershell
uv run python run.py prepare ace-music
uv run python run.py run tasks/038-ace-music-demo.json
uv run python run.py worker --task 038-ace-music-demo
```

首次准备需要构建镜像并下载模型权重；下述历史 GPU 数据仅针对当时的实验配置，修改后仍需重新验收。生成请求一旦提交且结果不确定，不自动重复提交。

## L40S 冷启动实验（独立配置）

`model.fast-start.json` / `app_fast_start.py` 不替换正式配置。
针对单容器单请求：vLLM 最多一个活跃序列、关闭 TorchInductor LM 编译但保留单序列 FULL_DECODE_ONLY CUDA Graph；关闭音频解码器编译（DiT 默认也不开）。
保留 BF16、原始权重、4 GiB KV cache、完整 warmup、采样和生成时长；不启用 GPU 快照，不增加常驻容器。
最后一个构建层只修改固定版本 v0.3.2 的两个源码锚点，匹配失败则停止构建。

历史单 L40S：首次 engine 初始化 193.04 s，暖态 30 s 音乐 token 阶段约 6.1 s。
应以同卡型、同 prompt/seed、两个连续 30 s 请求比较初始化、首次请求、暖态请求及有效 FLAC；关闭编译后不保证逐样本一致。
仅保留为可选实验，不将快启动配置替换默认配置。

```powershell
uv run modal deploy models/music-001-ace-music-v1-flash/app_fast_start.py
```

独立 app 名：`009-ace-music-v1-flash-fast-start`。实验结束立即停止该 app，并验证容器释放。

### 2026-12-20 单 L40S 实测

相同权重、prompt、seed=42、30 s 音乐；原始配置历史记录与新容器对比（非同一物理主机）。

| 指标 | 原配置 | 快启动 |
|---|---:|---:|
| LM 初始化 | 141.80 s | 117.24 s |
| Engine 初始化 | 193.04 s | 156.41 s |
| 首次请求执行（receipt） | 204.38 s | 169.89 s |
| 正式音乐 token 阶段 | 6.1 s / 123 tok/s | 6.8 s / 110 tok/s |
| DiT 单窗口 | 0.91 s | 0.91 s |
| 解码单窗口 | 0.41 s | 0.81 s |
| 暖态请求执行（receipt） | 未同口径复测 | 12.27 s |

候选同容器连续生成两个 30 s FLAC，均完成、哈希相同；权重缓存复用成功。日志及音频保存在 outputs/ace-fast-l40s-2af83c11b/。
Engine 冷启动减少 19.0%，但 token 吞吐降低约 10.5%，DiT 首次条件编码仍约 31 s。保留为独立可选配置，不将其宣称为推理加速版。后续应单独验证 LM 编译保留、单序列图捕获以及 DiT 首次 kernel 初始化；不再盲目开启 GPU 快照。
实验 app 已停止，容器清单为空；未做主观听感评估。


## NanoVLLM on NVIDIA L40S (experimental, 2026-12-20)

The pinned ACE v0.3.2 source includes a hand-written Qwen3.5 NanoVLLM path. Although its documentation primarily validates ROCm/HIP, its runner uses PyTorch CUDA graph APIs and Triton. We tested this path on NVIDIA L40S with BF16 (`--bits 16`), the same DiT/decoder, same 30 s prompt and seed, same model weights and Volume cache. It completed two real generations successfully.

| Metric | vLLM fast-start BF16 | NanoVLLM BF16 |
|---|---:|---:|
| LM weights load | 117.24 s | 5.28 s |
| Engine initialization | 156.41 s | 76.35 s |
| First request wall | 177.69 s | 94.42 s |
| First request receipt | 169.89 s | 89.34 s |
| Warm 30 s request wall | 13.47 s | 11.78 s |
| Warm 30 s request receipt | 12.27 s | 10.09 s |
| Music-token decode | 110 tok/s | 140 tok/s |
| DiT (16 steps) | 0.91 s | 0.92 s |
| Audio decoder | 0.81 s | 0.41 s |
| Sampled GPU peak | 16,289 MiB | 12,193 MiB |

Historical logs show that NanoVLLM's first plan token incurred about 29.5 s of first-use Triton/JIT work; the full engine initialization includes this warmup/capture cost. Its model weight loading itself was 5.28 s. This is not a free cold start: the kernel compilation cost is paid on the first container. The subsequent 30 s request completed in 10.09 s. A second independent Modal container reused the persisted Triton cache: first plan token latency fell from 29.5 s to 12.7 s, LM warmup from 42.41 s to 25.97 s, and engine initialization from 76.35 s to 59.00 s; its warm 30 s request completed in 10.19 s. Both NanoVLLM files are valid 48 kHz stereo 30 s FLAC; repeated same-seed NanoVLLM outputs have identical SHA-256. They are not byte-identical to the vLLM output, and subjective listening / quality evaluation remains outstanding.

Candidate files: `model.nanovllm.json`, `app_nanovllm.py`. The default `model.json` remains vLLM and is unchanged. The candidate Modal apps were stopped and their containers released after both tests. The container list was empty. Keep NanoVLLM opt-in until listening and broader prompt/seed regression checks pass.


### Next engine work

- Keep NanoVLLM as the leading L40S candidate, opt-in only until audio listening and multi-prompt regression checks pass.
- Continue testing persistent Triton cache across independent Modal containers; the second cold boot already reduced engine initialization to 59.00 s.
- If retaining vLLM, test a narrower CUDA Graph capture with compilation still enabled, then evaluate newer vLLM `-O1` and weight-loading paths. Newer vLLM preload/IPC cache requires a resident per-GPU daemon; that daemon must survive the engine restart, so it does not automatically solve a full Modal container cold start.
- Do not replace ACE's LM with SGLang as a drop-in: the upstream ACE backend matrix does not list SGLang for this custom looped Qwen3.5 LM. It would require a custom model implementation, stage-specific logits processors, and validation of recurrent-state/cache semantics.


## NanoVLLM vs vLLM: multi-prompt L40S evaluation (2026-12-20)

According to the locally recorded comparison manifest, a matched six-sample evaluation was run on two separate L40S Modal Apps. Both used the pinned ACE v0.3.2 release, the same BF16 model/DiT/decoder weights and model Volume, 30 s output, identical prompts and seeds, and the same sampler defaults. Only `--lm-backend` changed. The production `model.json` stayed on vLLM.

| Metric | NanoVLLM | vLLM |
|---|---:|---:|
| LM load | 4.72 s | 168.29 s |
| Engine initialization | 86.12 s | 221.74 s |
| First request execution | 97.46 s | 232.84 s |
| First request wall | 102.49 s | 248.81 s |
| Warm request execution mean (5) | 10.60 s | 10.82 s |
| Warm request wall mean (5) | 11.91 s | 12.19 s |
| Music-token rate | ~140.0 tok/s | ~123.5 tok/s |

NanoVLLM reduced measured engine initialization by 61.2% and first-request execution by 58.2%; LM load was about 35.7x faster. Warm end-to-end generation improved only about 2.1%, while music-token decode improved about 13.4%. The large practical gain is therefore cold-start and token-stage efficiency, not a dramatic reduction in the already-fast warm end-to-end request.

The three prompt families were cinematic/cosmic, electronic/night-drive, and acoustic/folk, each with seeds 42 and 123. All 12 outputs passed FFprobe validation: FLAC, 48 kHz, stereo, exactly 30 s. `ffmpeg volumedetect` found finite, non-silent levels; paired mean/peak levels are recorded in `outputs/ace-backend-eval/comparison.md`. Same-prompt/seed audio hashes differ between backends, so outputs are not bitwise equivalent. This is not by itself evidence of lower quality; human listening remains the quality gate.

- Machine-readable measurements: `outputs/ace-backend-eval/comparison.json`
- Side-by-side listening page: `outputs/ace-backend-eval/listen-ab.html`
- NanoVLLM audio: `outputs/ace-backend-eval/ace-nanovllm-eval-6ea4c093/`
- vLLM audio: `outputs/ace-backend-eval/ace-vllm-eval-d4b03672/`

The historical closeout reported both experiment Apps stopped and Modal container list empty; this revision has not made any new GPU allocation. Keep NanoVLLM opt-in until the six paired outputs are listened to and broader regression checks pass; do not switch the production default solely on speed numbers.

### Offline replay plan

The experimental profiles use distinct app names; the default model registry continues to select only `model.json`.
To compare the exact six-sample request fixture and configuration fingerprints without deploying, allocating GPU resources, or downloading media:

```powershell
uv run python scripts/benchmark_ace_backends.py --backend nanovllm
uv run python scripts/benchmark_ace_backends.py --backend vllm
```

These commands only print JSON plans. Full evaluation requires separate, explicit deployment and bounded GPU authorization; no GPU generation is performed by this script.
The historical raw outputs are local ignored artifacts and are not included in this repository.

## Open Grand 钢琴作品

在仓库根目录使用已配置 Modal 的虚拟环境运行。每次指定新标题，单卡 L40S 生成一次。省略 --grand 可只保存到本地输出目录。

~~~powershell
$env:PYTHONPATH = $PWD.Path
.venv\Scripts\python -m modal run models/music-001-ace-music-v1-flash/piano.py --title QuietOrbit --grand "D:\a_programming_list\A-Python-Project\wk08\AgentScape"
~~~

outputs/ace-piano/标题/ 包含 FLAC、模型原始 ABC、MIDI、MusicXML 和 session.json。普通音频任务维持单文件返回。钢琴入口从同一会话的分页事件提取乐谱，音频合成的细节可能与谱面不同。--grand 仅将最新版 MIDI 和曲名写入指定站点的 public/ace-piano/latest.json，访问该站点的用户可以读取。进入音乐厅，启用声音，载入 009 最新作品，播放。

若本地转换中断，可复用已有会话，无需再次申请 GPU。

~~~powershell
uv run --script models/music-001-ace-music-v1-flash/export_score.py outputs/ace-piano/QuietOrbit --grand "D:\a_programming_list\A-Python-Project\wk08\AgentScape"
~~~
