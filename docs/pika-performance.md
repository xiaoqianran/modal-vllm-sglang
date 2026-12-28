# Pika H3 Flex 性能验收与优化边界

日期：2026-11-25；RTX PRO 6000；PC2 workspace zhangchenzer。
原生引擎固定 SGLang Nightly 1173264b58；同一已验证 Volume 缓存。

## 旧版实测：不要混淆引擎、SDK 与传输

正式 App [002-pika-h3-flex](https://modal.com/apps/zhangchenzer/main/deployed/002-pika-h3-flex)，
revision 1，部署哈希 `811d65ba6c9931c00dfeea704a7a8489d38f16df6018c0f861752a3cb763e1e6`。
原始证据保存在 PC2 `outputs/025-pika-production-acceptance-040336/`。

| 指标 | T2VA 480p | FL2VA 480p | 缩容后 T2VA 480p |
| --- | ---: | ---: | ---: |
| 引擎生成 | 24.29 s | 28.47 s | 24.54 s |
| SDK 提交至结果返回 | 36.30 s | 41.02 s | 28.18 s |
| 保存跨度（含两次 commit） | 7.717 s | 5.882 s | 1.395 s |
| 本地 MP4 下载 | 2.005 s | 2.312 s | 4.319 s |

首条 HTTP POST 15 ms、内容 fetch 12 ms；首尾帧 HTTP POST 51 ms、两个云端输入读取 2.016 s。
因此不能将 SDK 总耗时减去引擎耗时后直接称为 Modal SDK 网络延迟。保存、帧读取、
平台调度、持久化、状态轮询均在不同计时边界内。

## GPU Snapshot 真实命中

| 启动 | 调用至 GPU Ready | 引擎初始化（历史值） | 捕获 ID |
| --- | ---: | ---: | --- |
| 首次创建 | 344.37 s | 262.95 s | a07fa23ddead43af8ca0f08d2d755d81 |
| 第二次创建 | 239.88 s | 194.55 s | f3dabc645ecd466f8bc016b4cb34593a |
| 第三次自然冷启动 | 87.32 s | 194.55 s | f3dabc645ecd466f8bc016b4cb34593a |

第三次启动前容器列表为空，未重新部署；新容器 ta-01M88FMZ205CNX2YXPQ65JRVQR 的平台日志为
`Restoring Function from memory snapshot.`，同一捕获 ID，后置钩子 4.43 s。
这证明恢复真实发生，但未说明平台恢复仅耗时 4.43 s；端到端是 87.32 s。
平台可能为不同 Worker 类型生成多个快照，重新部署也可能使旧快照失效。
参考 [Modal Memory Snapshots](https://modal.com/docs/guide/memory-snapshots)。

## 低风险修改

- Pika 的内置预热由 1344×768 改为 `--warmup-resolutions 864x480`。
  保留模型合法预热时长，实际预热步数由固定 SGLang 版本决定（此前为 2/6），
  不修改真实请求六步采样、输出尺寸或时长。增加 768p/16:9 真实业务档位 1344×768，
  旧任务显式 480p 不变；未声明的 768p 比例仍拒绝。
- Pika 缩容窗口 60 秒，最少容器 0，最多容器 1；不常驻 GPU。
- 首尾帧使用挂载内精确 size/SHA-256 验证的内容，挂载缺失、陈旧或校验失败时回退
  SDK 权威读取；两帧最多两路并行。不调用 Volume reload，不读取不受约束的输入文件。
- 视频本地状态轮询从 2 s 改为 0.5 s；只涉及容器内部的只读状态请求，不增加重复生成。
- `save.attributes.commit_ms` 分别记录 submitting、running、collecting、completed 持久化耗时。
  保留四次安全屏障，不因单次保存耗时偏高而破坏恢复语义。
- 云端遥测写入最多合并 250 ms 或 128 条事件；发布/flush 控制立即结束合并窗口，
  不为此延迟业务，保持独立不可变分片与 SHA-256 验证。降低 Volume 小文件写放大。

## Offload 与传输研究

旧版两次文本编码器 layerwise offload 初始化为 28.63 s 和 24.04 s，视频 VAE 为 3.24/3.25 s。
旧版日志显示 text_encoder host pinned 46.18 GB，video_vae host pinned 4.50 GB；
480p 实际采样峰值约 79.6 GiB。Pika 使用原生六步适配器，不能用通用低步数或低精度替代。
当前不盲目修改 text_encoder residency 或 `performance-mode=speed`，需在高分辨率实测峰值
和相同请求的延迟/质量对比之后，再单独验证不同 residency。
参考 [Pika H3 Flex 模型卡](https://huggingface.co/Pika-Labs/Pika-H3-Flex)、
[SGLang MiniMax H3/Pika cookbook](https://github.com/sgl-project/sglang/blob/1173264b58/docs/cookbook/diffusion/MiniMax/MiniMax-H3.mdx)。

本地小 MP4 下载主要受首块等待影响，不能从数百 KB 小文件的吞吐量推断大文件带宽。
保留现有单遍 SHA-256、Volume V2 大文件可恢复传输、CPU 下载与 GPU 推理解耦。
不通过取消输出校验、伪造完成状态或重复生成来优化传输。

## 新版正式部署验收

revision 2，部署哈希 `b4323691a4242b9fe3cc73e3ad26b5a01f1d022cc23812ede84a23ac12c86d81`；
缓存指纹未变，部署校验 4.750 s。实测证据位于 PC2 `outputs/026-pika-light-warmup-043818/`，
包含 evidence.jsonl、timing-summary.json、modal-runtime.log 与三条完整 MP4。

- 新捕获：GPU Ready 219.247 s，初始化 178.739 s，864×480×124 帧、2/6 步预热 68.23 s。
  后置钩子 3.038 s；三个真实任务同容器同 capture ID，末次健康检查 0.891 s。
  新 revision 的跨容器快照恢复尚未重新测量；旧 revision 已真实恢复验证。
- 真实输出均为 5.167 s、H.264/AAC，完整 FFmpeg 解码、尺寸及 SHA-256 均通过。
  480p 同 prompt/seed 与旧版文件 SHA-256 完全一致。

| 指标 | T2VA 480p | T2VA 768p | FL2VA 768p |
| --- | ---: | ---: | ---: |
| 实际分辨率 | 864×480 | 1344×768 | 1344×768 |
| SDK 提交至结果返回 | 28.974 s | 73.852 s | 97.944 s |
| 引擎任务等待（含轮询） | 24.667 s | 70.580 s | 93.632 s |
| HTTP POST | 12.550 ms | 6.039 ms | 57.772 ms |
| 读取输入帧 | 不适用 | 不适用 | 0.716 s |
| 保存跨度 | 1.149 s | 0.973 s | 1.231 s |
| 四次 commit 合计 | 2.480 s | 2.577 s | 2.854 s |
| 本地下载 | 2.068 s | 2.168 s | 4.246 s |
| 下载首块等待 | 2.061 s | 2.159 s | 4.237 s |

所有云遥测 manifest 均 complete=true，errors=0，dropped=0，分片校验通过。
480p SDK 相对旧版首次样本缩短 20.2%，但旧版另有 28.18 s 样本，不能宣称稳定加速 20%。
保存跨度相较旧版 7.717 s/1.395 s 已降至 1.149 s；Volume 时延存在波动，不能单独归因于合并写入。
768p 首尾帧读取较旧版 480p 2.016 s 样本更短，但两种分辨率与挂载状态不同，不作严格 A/B 结论。
小 MP4 下载仍主要等待首块；未改变产物下载协议及验证，尚无稳定下降证据。
本轮显存采样整体峰值 86067 MiB（约 84.05 GiB），保留现有 offload/精度策略；
480p 与 768p 文生 manifest 采样峰值分别为 80863/83339 MiB，采样间隔 5 s。
不宣称完整画质主观评测已完成。768p 仅验收 16:9、约 5 s，其他比例及更长时长不作结论。

回归：PC2 全量 pytest 319 passed、206 subtests passed、18 warnings。

## 快照与预热全因素对照

2026-11-25 对同一 768p 任务执行四组共 12 条真实视频，分别验证 GPU Snapshot 与 480p 预热开关。详见 [快照与预热全因素实测](pika-snapshot-benchmark.md)。


## 单 GPU 双输入结果发布流水线

正式 SDK 路径启用 `max_inputs=2`、`target_inputs=1`、`max_containers=1`。
视频仍在同一个推理锁内完成提交、等待、获取 MP4 和有界 Writer 入队。
后台复用图片的 PreviewWriter，原子写入媒体和 collecting 元数据后执行第一次
发布 commit，随后写入 completed 并执行第二次发布 commit；只有成功后才返回
Future 回执并通知交付。64 MiB 以上媒体沿用同步保存，不新增视频大小限制。
四个业务持久化屏障、job_id、SHA-256、输出身份及原有恢复协议均保留。

提交可能已被接受、running 回执提交失败、非终态 wait 异常时，本容器拒绝后续
正式 GPU 请求；明确拒绝、终态失败或已完成后的 fetch 失败不误判为仍在推理。
不自动重放推理。失败的发布 Future 不代表媒体不存在，继续使用现有终态证据与
SHA-256 恢复机制。

性能观测：`generate_one_completed` 记录 checkpoint_commit_ms、
publication_wait_seconds、publication_commit_seconds；`volume_commit` 日志
区分锁等待和实际 RPC 时间、线程及状态。异步发布增加 hash_media/write_media
遥测，保留 telemetry 独立提交；尚不合并 checkpoint，也不更改引擎或画质。

部署门槛：固定同一 GPU、引擎、种子、768p/5s 对照至少 12 条视频，测量实际
生成间隔、整批完成时间、Commit 锁竞争、CPU/RAM 峰值、文件解码与 SHA-256。
真实容器中还应验证故障恢复，不能仅凭线程模拟推断 Modal 性能。
配置变化会改变 spec hash 和结果命名空间；必须先排空原版本批次，再部署，
旧任务继续按原版身份恢复，不自动迁移或重发。直接 HTTP API 不属于此次
正式 SDK 推理锁的并发保证范围。


## GPU Snapshot 与安全 Group Commit

- 恢复 Pika 的 `memory_snapshot: gpu`；保留 PRO 6000 → B200+ → H200、
  4 CPU / 24 GiB、双输入、单推理槽及 60 秒缩容。历史关闭发生于增加 GPU
  回退的提交 7749657，提交记录未说明必须关闭的原因。快照由 Modal 针对
  兼容 Worker 创建；新部署及硬件变化可能重新捕获。恢复前核对实际 GPU
  型号和模型缓存身份，已知型号不匹配时拒绝引擎准入。此前的快照命中
  结果不能替代当前 CUDA/GPU 配置的实测。
- 复用 SerializedCommitVolume，采用请求登记、最多 25 ms 合并窗口、单次
  物理 commit 及逐请求回执。只有在本轮切分点前已登记的持久化请求才能共享
  回执；执行期间到达的请求必须等待下一轮。任何失败均传播给本轮所有成员，
  不自动重试或推断成功。原有四个逻辑业务屏障及媒体先于 completed 回执的
  顺序不变。顺序依赖的屏障不可合并；无并发时仍分别提交。
- 正常视频结果的遥测 manifest 在 collecting 成功之后、completed commit
  之前写入，与最终回执共用提交；大于 64 MiB 的同步回退也采用相同顺序。
  失败路径、遥测写入失败和图片原有发布行为仍保留。最终回执等待时长及
  物理 commit 耗时由结构化日志记录，不将尚未结束的最终 commit 伪装成
  manifest 中已完成的耗时。正常视频不再单独为 manifest 提交第五次 commit。
- `volume_commit.requests` 表示物理提交覆盖的逻辑请求数；该日志还记录
  锁/合并等待、实际提交耗时及状态。须用真实批次验证实际合并率、GPU 间隔
  和吞吐；线程测试不代表 Modal 存储时延或快照恢复成功。生产更新前应排空
  旧批次，避免配置哈希变化影响旧任务恢复。

## 2026-12-07：不改变精度的冷启动优化（本地接入）

- 当前 Pika 固定 Nightly `1173264b58` / CUDA 13.0，已包含 [#46177](https://github.com/sgl-project/sglang/pull/46177) 的 JIT 缓存软链接修复，但原版未将 SGLang 自身的 JIT 缓存自动归入 `SGLANG_CACHE_DIR`（[#35621](https://github.com/sgl-project/sglang/pull/35621) 尚未合入）。
- 参照 [#55582](https://github.com/sgl-project/sglang/pull/55582)，在引擎子进程启动前显式设置 SGLang、JIT、Triton、Inductor、CUDA、FlashInfer 缓存路径。使用现有私有 Volume，按部署版本、配置哈希、实际 GPU、驱动及 CPU 型号/特征隔离；身份缺失、手动未版本化部署或目录创建失败时保留原启动逻辑。仅供同一可信项目的 worker 复用，不跨租户共享可执行缓存。
- 两个 Pika 配置均在镜像构建阶段对 SGLang、Transformers、Diffusers 预编译 Python 字节码。此方式不需要运行 GPU 预热；可能增加镜像体积。首次缓存为空仍需编译，未见过的形状也可能首次编译。
- 不改变模型权重、采样步数、分辨率、VAE、DiT offload、GPU fallback、Snapshot 或 CUDA 版本；不重新下载权重。缓存写入沿用现有 Volume 持久化机制。
- [#51774](https://github.com/sgl-project/sglang/pull/51774) 并行预读仍为开放 PR，且其 H3 测试用 192 GiB 主机内存，当前配置为 24 GiB；[#51501](https://github.com/sgl-project/sglang/pull/51501) 和 [#54525](https://github.com/sgl-project/sglang/pull/54525) 的直接 GPU 加载不能未经显存实测就用于当前 PRO 6000 offload 策略。暂不升级固定 Nightly 或启用这些选项。
- 上游 #55582 作者的 B200 测试从启动到首次去噪为 101.8 s（无缓存）/ 72.3 s（kernel）/ 88.7 s（字节码）/ 60.1 s（两者）；并非 Pika PRO 6000 或完整视频交付实测。当前仅做本地回归，需重新构建镜像并分别测量空缓存、同硬件新容器缓存命中、热推理与完整结果，才能评价实际收益及输出一致性。

## 2026-12-07：单卡 PRO 6000 有界预读实验

- 固定 RTX-PRO-6000（无 GPU 回退）、原生 Pika FL2VA、CUDA 13.0、6 次去噪、5 秒、480p/768p；正式 `model.json` 的 GPU 策略、精度与 offload 保持不变。
- 参照 [SGLang #51774](https://github.com/sgl-project/sglang/pull/51774)，在启动 SGLang 子进程后并行读取已校验权重的有限区间。只读取 FL2VA 的索引所列 safetensors，按组件大小优先；不读取 Ref2VA、不写权重、不下载、不启用不兼容的 upstream CLI flag。
- 预读默认关闭。实验要求显式 FL2VA、单卡 PRO 6000、Snapshot off，无组件路径覆盖。默认申请 4096 MiB，实际限制为申请量与可观察主机/cgroup 空闲内存 25% 中较小者；最多四个 8 MiB 缓冲区，动态内存压力检查，20 秒开始停止接收新读任务，引擎健康检查结束时清理助手。缺少可靠内存数据直接跳过，I/O 失败不影响正常推理。
- Pika 本地 HTTP 健康轮询间隔从 3 秒降到 0.5 秒；只减少检测就绪的等待，不代表 GPU 推理加速。
- 上游 [#52218](https://github.com/sgl-project/sglang/pull/52218) Registry 延迟发现已包含在固定 Nightly，无需重复移植。
- 独立 A/B 工具：`python -m tools.pika_cold_start` 仅生成实验计划，`python -m tools.pika_cold_start --execute --order control-first` 在当前 Modal profile 检查原有权重清单后才创建临时应用。可用 `--order prefetch-first` 反转顺序减少宿主缓存偏差；两组均以相同 CPU、主机内存、CUDA 及同一 checkpoint 运行。可通过 `--cpu 8 --memory-mib 65536` 建立另一组主机资源对照。不会部署或替换正式应用。
- 记录 SDK 到 engine ready 与引擎初始化耗时，后续两次相同 prompt/seed 生成、资源峰值、MP4 完整性和音视频解码帧 SHA256；核对 GPU 名称、版本、缓存指纹及探测时容器 ID。输出不完全一致时标记 nonidentical_output，不推定视觉质量下降。当前指标不等同首次 DiT forward；主机页缓存状态也不能据此证明完全一致，必须用多轮反序实验解释。
- 当前 Modal profile 的 Pika 权重清单缺失，尚未构建云端镜像或提交 GPU 任务，不自动下载权重或更换账号。仅验证本地代码、实验计划、回归和异常清理。


## 2026-12-08: SGLang v1.0.0 migration candidate

- The 11/24 baseline produced four 1344x768 videos on one RTX PRO 6000.
  Control/prefetch SDK readiness: 134.33/120.21 s; first generation: 156.76/158.03 s;
  warm generation: 79.59/80.76 s. Both pairs of decoded audio/video hashes match.
  One A/B pair does not establish a repeatable prefetch speedup.
- Candidate: official PyPI 1.0.0 CPython 3.12 Linux x86_64 wheel, independent
  CUDA 13 hash lock, same weights, six steps, offload, no quantization, snapshot off.
  Preserve the existing model.json and 11/24 GPU profile until real GPU acceptance.
- Benchmark with `python -m tools.pika_cold_start --model-spec models/video-001-pika-h3-flex/model.rtx-pro-6000-sglang-1.0.0-cu130.json --single-arm control --execute`.
  This runs an ephemeral app rather than replacing the deployed service. Compare
  both decoded streams against the original control report before promotion.
- 12/07 nightly 2d0875fb4a contains #49080, #53506, #54471 and #51966;
  the v1.0.0 release branch does not contain their original merge commits.
  Equivalent backports are not ruled out by ancestry. NVENC is opt-in and
  changes lossy encoding, so leave it disabled. The multi-GPU changes do
  not establish a single-card speedup. Do not change weights or sampling.

## 2026-12-08: selected December 7 Nightly

- Target changed to official Nightly `1.0.1.dev20261207+g2d0875fb4a`. Retain v1.0.0 as an independent comparison and the 11/24 profile as the last accepted fallback.
- Use a separate hashed CUDA 13 lock. Keep single PRO 6000, original six-step Pika adapter, existing model cache and offload; do not enable NVENC, quantization or new quality modes.
- Smoke/latency acceptance: `python -m tools.pika_cold_start --model-spec models/video-001-pika-h3-flex/model.rtx-pro-6000-sglang-20261207-cu130.json --single-arm control --execute`. Verify two real MP4s and compare decoded audio/video to the 11/24 control. Only promote the production defaults after GPU acceptance.
