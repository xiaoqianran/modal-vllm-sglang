# MiniMax Omni 双 GPU 扩容实验

## 目标与边界

032/033 的实际日志显示同一批任务的首个容器承担全部 24 次生成，第二个容器初始化完成时已错过有效并行窗口。模型初始化约 125–155 秒。Modal GPU Snapshot 按底层 Worker 类型覆盖，同型号 GPU 不意味着所有 Worker 共享一个快照。官方文档： https://modal.com/docs/guide/memory-snapshots 。本轮增加证据，不尝试强制 GPU 内存跨容器传输，也不改变模型权重和产物协议。

## 实现

- `snapshot_capture_started` / `snapshot_capture_ready` / `model_ready`：关联 capture ID、捕获源及当前 container ID、GPU 型号与 compute capability、驱动、CPU flags 哈希、部署版本和 spec hash。硬件字段不可查询时为空，不影响推理。结合 Modal 平台的 Creating / Restoring 事件判断冷启动或恢复，不能将 3 秒 post-snapshot hook 当成完整恢复时间。环境信息相同也不能证明底层 Worker 类型完全相同。
- MiniMax Omni 默认 `min_containers=0`、`max_containers=2`、`buffer_containers=0`，保留已有输入并发及缩容窗口。取消额外空闲缓冲，并不禁止 Modal 原生自动扩容。
- 可选本地批量控制器：仅对独立、同版本的 4096×2304 / 6 steps T2I 批次启用，沿用批量 admission 和实际生成提交，不创建空转 GPU 请求或额外常驻 CPU 服务。估计单 GPU 每图 12.5 秒，第二 GPU 可用前的额外延迟 180 秒，至少节省 30 秒才主动申请。参数是来自历史日志的保守实验估计，不是账单测量。
- 申请临时 `min_containers=2`，每 5 秒观察剩余工作与控制面输入；出现双容器并行输入、收益不足、无工作、超时或正常停止时恢复初始配置，窗口上限 300 秒。原始设置先写入已有 Modal provisioning Dict，跨进程租约保护，版本或外部设置变化不盲目覆盖。API 无服务器端 TTL；进程硬终止、网络故障或无法证明租约所有者停止可能使临时配置残留，必须人工复核恢复，不能宣称强杀时必然自动缩容。
- 已经启动或归档的任务保持原计划，不迁移、不重新提交。只在新实验中启用主动扩容。

## 下一轮验收（本轮不执行）

1. 运行离线测试：`uv run pytest tests/test_scaling.py tests/test_memory_snapshot.py tests/test_deploy_only.py -q`，再执行全量回归。额外检查普通 worker 仍可提交任务。
2. 准备新部署版本并核对 `uv run python run.py check-scaling minimax-omni`。在同一部署使用不同的新任务 ID，分别测试 8/12 张、24 张与更大批次，保持提示词、分辨率、步数一致。每次记录开始前实际 runner 数、backlog、部署 revision；冷启动测试需确认上一批容器退出。
3. 对照普通 worker 与主动模式：`uv run python run.py worker --task <新实验任务名> --active-scale`。不覆盖或复用 032/033 原任务。观察每个 container ID 的开始、ready、首张、末张、完成数与时间重叠，验证确有实际双 GPU 推理；单有 2 个容器不算通过。记录 Snapshot ID 与平台创建/恢复日志，以及等待、引擎初始化、GPU 推理、发布耗时。至少重复几轮，避免把首次构建快照当作稳态。
4. 对照 GPU 总占用秒数、任务端到端耗时、单图耗时与空闲尾部。短批次不触发主动 override；长批次不强制要求 GPU 供应一定充足。延迟过大应放弃主动申请。正常退出后用 `check-scaling` 核对 min=0、buffer=0；进行 RPC 丢回复与进程终止的恢复测试。
5. 如控制器异常退出，先确认原 worker 已停止，再执行 `uv run python run.py restore-scaling minimax-omni`，随后复查控制面。若租约仍有效、无法证明原所有者结束、配置被其它操作者修改或 API 不可用，应拒绝盲目覆盖，保留恢复凭证供人工核查。实验期间不要并行手工更改 autoscaler 或滚动部署。此模式不默认启用，真实双 GPU、费用及硬终止恢复通过后再决定是否默认开启。

## 说明

主动扩容是请求容量，而不是指定任务去某个容器。实际资源可用性与 Modal 调度决定能否并行。当前 GPU/CUDA 依赖方案不在本轮变更范围内。

## 005 / 006 单卡对照

在仓库根目录执行 `uv run python -m tools.compare_minimax` 离线核对参数。加 `--execute` 会产生 Modal 费用，依次启动两个临时应用，使用已有的共用权重清单。每次运行生成独立项目，在 model-store 中保留图片和回执。中断后先检查输出，重新执行会创建新项目并重新计费。

每个应用最多一个 RTX PRO 6000 容器，目标输入 1、最大输入 2、无额外缓冲。先测应用启动到 deployment_info 返回的总时间（包含镜像准备、排队及引擎初始化，当前 Modal 临时应用禁用内存快照），再独立预热一次。串行与双请求分别生成同种子的四张图，按客户端整批墙钟时间计算每分钟完成数。请求耗时包括远程调用、锁等待与落盘。双请求测的是流水线重叠；要判断引擎锁开销，请核对 generate_one_completed 中的 lock_wait_seconds、inference_slot_seconds 和 publication_wait_seconds。

本实验保留各引擎自己的文本编码器加载和输出传输方式。单轮结果仅用于诊断，固定顺序可能有缓存偏差，不能据此推断纯内核速度、画质或快照恢复耗时。

### 2026-12-25 单轮实测

项目 `compare-5c0efaa5c937`，共享清单指纹前缀 `81ab0d62c4ee`。2048×1152，6 步，预热一张后每组四张，串行在前。以下时间单位均为秒。

| 服务 | 启动至就绪 | 串行整批 | 双请求整批 | 串行平均占锁 | 串行平均等待发布 | 双请求平均等待锁 |
|---|---:|---:|---:|---:|---:|---:|
| SGLang | 321.05 | 26.07 | 21.44 | 5.29 | 0.93 | 3.19 |
| vLLM-Omni | 587.75 | 62.44 | 35.06 | 8.00 | 7.11 | 3.17 |

两边各 9 张 PNG 解码及尺寸检查通过，各自 4 对 RGB 像素相同。应用 ID 分别为 `ap-FKCJtASsC9UF9i9EvkWTmz` 和 `ap-FNL2iLdDoZAzyTLFyG9F39`。Omni 日志中加载权重为 91.59 秒。串行等待发布范围 3.93–12.13 秒，包含等待异步结果写入器完成的时间，不能直接归因于卷或 Base64。后续应交替运行并拆分编码、写入及提交耗时。

### 2026-12-25 合并图片遥测提交后复测

项目 `compare-be78339bfccd`，运行参数同上。应用为 `ap-0vL7KeslJNDRWxWH9fHAVb` 和 `ap-w6DbdLy6MBPxNAj1PYltkJ`。两边均核对 9 份完成回执和对应的独立遥测清单，9 张图片解码通过，4 对 RGB 一致。

| 服务 | 串行四张秒数 | 双请求四张秒数 | 串行平均发布等待秒数 | 其中提交阶段秒数 |
|---|---:|---:|---:|---:|
| SGLang | 36.71 | 27.29 | 3.23 | 3.21 |
| vLLM-Omni | 38.28 | 28.68 | 3.20 | 3.18 |

两个应用各自的 volume_commit 日志从 34 条降至 25 条，独立遥测提交均从 9 降至 0。每次生成保留提交意图、媒体与 collecting 回执、最终 completed 回执三道持久化边界。可选遥测随最后一次提交写入，失败时保留备用发布路径。完整等待时间取 generate_one_completed 的 publication_wait_seconds，提交阶段取 publication_commit_seconds，后者包括两次提交及中间的清单与回执写入。旧版 Omni 串行平均等待 7.11 秒，其中 7.09 秒处于提交阶段。

写入线程的单次物理提交均值在 SGLang 从 0.44 秒升至 1.41 秒，在 Omni 从 2.80 秒降至 1.65 秒。两轮运行环境有差异，不能将端到端变化全部归因于本次修改。

用 `uv run python -m tools.benchmark_publication_barriers` 在临时 CPU 容器与 V2 卷上隔离测量提交顺序。12 组交替顺序，每次使用新的 4 MiB 数据。回执中位数从 496.8 ms 降至 480.3 ms，含遥测的全部提交中位数从 539.9 ms 降至 480.3 ms。该实验模拟提交顺序，不含 GPU、推理和实际遥测序列化。

### 2026-12-25 并发边界与提交窗口

- vLLM-Omni 0.34.0 的 `MiniMaxH3ImagePipeline` 只接受一个提示词和单张输出，未声明 `supports_request_batch`。单卡普通模式下，`diffusion_engine.py` 在能力检查不通过时拒绝 `max_num_seqs > 1`。维持默认设置。
- SGLang 1173264b58 的 `MiniMaxH3ImagePipelineConfig.get_supported_task_types()` 从实际模型清单读取 t2i 和 edit。基类 `PipelineConfig.supports_dynamic_batching()` 要求全部任务属于 T2I 或 T2V，所以当前含 I2I 的模型不能通过调度器的动态合批检查。升级模型或引擎后需要重新核对。
- 同容器可以并行准备输入、等待推理及写入不同结果。只在有两个及以上输出被占用时保留 25/100 ms 自适应提交窗口。单任务直接提交，保留已有的分组边界和失败传播。若生成前检查点返回后发现写入器已失败，先恢复 pending，再抛出错误，不向引擎发送请求。

复测项目 `compare-29178906983d`。两套引擎各 9 张图片、9 份完成回执与遥测清单通过核验，各自四组串行与双请求输出逐像素相同。每个应用 28 次逻辑提交请求合并为 25 次物理提交，其中 19 次窗口为零，6 次保留 100 ms 窗口。

| 服务 | 串行四张秒数 | 双请求四张秒数 | 串行平均发布等待秒数 | 临时应用 |
|---|---:|---:|---:|---|
| SGLang | 34.08 | 29.90 | 2.74 | ap-hFeWaLQloOHgFNf2GVvA4h |
| vLLM-Omni | 35.90 | 29.46 | 3.09 | ap-OjSItl9VPz0ttAsNwTjLDh |

对比仅合并遥测的上一轮，串行用时下降，双请求用时上升。单次实验无法证明双请求有稳定增益。两个临时应用均已停止。
