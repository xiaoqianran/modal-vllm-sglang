# Volume V2 关键路径诊断（2026-11-29）

## 结论与证据边界

生产仍使用 Volume V2，model-store 的 /inference 挂载未退回 V1。
11 月 25 日 Pika 四次 checkpoint/保存 Commit 合计 2.480–2.854 秒
（见 pika-performance.md）。11 月 29 日生产日志中，单次物理提交稳定
约 3.6–5 秒，个别达到 7.69 秒。Group Commit 已实际工作，但不能消除
单次 RPC 本身的耗时。

生产容器 ta-01M8KR3HKETY22DTH62GD5PQDR 的样本（北京时间）：

| 时间 | 事件 | 物理 Commit | 合并请求 | 等待 |
| --- | --- | ---: | ---: | ---: |
| 21:52:08 | Worker | 4.550 s | 1 | 0.026 s |
| 21:52:12 | Preview Writer | 3.886 s | 2 | 4.537 s |
| 21:52:16 | Preview Writer | 3.941 s | 1 | 0.025 s |

从 started_monotonic_seconds 与 lock_wait_seconds 反推登记时间，
第一轮提交和 Writer 请求相隔 47.48 ms。原 25 ms 窗口已结束，
因此 Writer 需要等待下一次物理提交。21:40:53 样本相隔 48.61 ms。
这证明存在可减少的合并窗口遗漏，不证明物理 Commit 慢的底层根因。

## 真实 CPU 对照实验

命令：python -m benchmarks.volume_v2_commit

Modal SDK 1.6.4，临时 CPU App、ephemeral Volume V2、8 MiB 随机数据。
每次确认权威 SDK 读回的 JSON 和媒体内容；直接上传状态与挂载媒体
使用不重叠的写入路径，并检查后续挂载 Commit 不会回退直接上传的状态。

| 重复 | 挂载式 4 个 Commit 总耗时 | SDK 4 个 JSON 上传 + 媒体 Commit |
| --- | ---: | ---: |
| 0 | 2.140 s | 2.693 s |
| 1 | 0.374 s | 1.108 s |
| 2 | 0.355 s | 1.143 s |

不能将直接上传替换为生产默认路径：热态反而较慢，且会改变状态
写入协议与恢复边界。

现有 model-store V2 的隔离前缀测试：精确 fsync + replace 写入，
同样校验远程内容；实验成功结束并删除仅属于实验的唯一前缀。

| 重复 | 完整 /inference 挂载（GCP eu-west） | 窄子路径挂载（GCP us-east） |
| --- | ---: | ---: |
| 0 | 3.992 s | 1.580 s |
| 1 | 0.694 s | 0.291 s |
| 2 | 0.667 s | 0.289 s |

两组实际调度地区不同，不能单独归因于挂载范围；完整生产 Volume
在空载 CPU 容器也可快速 Commit，不能断言模型与产物混挂是根因。
此实验未复现长期运行、已加载模型的 GPU 容器状态。

固定 us-east 后重新对照，两个容器均实际调度至 Azure
（显式固定 GCP 被当前 Modal 账户拒绝，因此仅固定地区）。

| 重复 | 完整 /inference 挂载 | 窄子路径挂载 |
| --- | ---: | ---: |
| 0 | 2.243 s | 2.021 s |
| 1 | 0.313 s | 0.281 s |
| 2 | 0.288 s | 0.266 s |

同地区、同云厂商时热态差异约 0.02–0.03 秒，不能解释生产的
每次 Commit 约 4 秒。暂不拆分挂载或迁移 Volume。
后续需针对实际 GPU 容器、引擎加载前后、运行期间脏写及网络环境
进行等条件对照；本轮未验证这些因素的因果关系。

## 本轮代码优化

- 复用现有 SerializedCommitVolume，无额外线程、队列、服务或 Volume。
- 快速物理 Commit 保持 25 ms 合并窗口；最近一次成功的物理 Commit
  不低于 1 秒时，下一轮窗口上限 100 ms，有第二个就绪请求即结束。
- 请求切分点、失败传播和四个逻辑耐久性屏障不变。
- 日志单独记录 coalesce_window_seconds 与 coalesce_wait_seconds；
  不把等待合并窗口算成物理 Commit 耗时。
- 本地专项回归：63 passed（test_commit_coalescing、test_inference_pipeline、
  test_runtime_record_reads、test_preview_batch）。

预期收益只限于减少错过合并窗口导致的独立物理 Commit；
真实生产批次的合并比例、GPU 起始间隔、端到端吞吐仍需 A/B 验证。
保留 submitting、running、collecting、completed 持久化顺序。
不改变 GPU、模型、快照、缓存、媒体发布协议或部署状态。
