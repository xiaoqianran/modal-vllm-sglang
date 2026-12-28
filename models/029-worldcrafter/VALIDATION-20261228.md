# WorldCrafter RTX PRO 6000 学术研究验收（2026-12-28）

仅学术研究，按上游许可，不建立持久服务。首次 Base/Fast 各批准一次单卡 GPU；Fast 首次启动故障修复后，另行批准一次 Fast 重测。三次均有界执行，无自动重试，不曾重跑 Base。

## 环境与 CPU 下载

- 上游源码 `01b36b305bd69269dc3c4c9b77b0339c26cc52e5`，原生 uv lock、Python 3.11、PyTorch 2.10.0+cu128、CUDA 12.8、Diffusers 0.37.0、Triton 3.6.0。
- Modal SDK 1.7.1，modal-benchmark 1.5.3，Volume V2，三个独立清单并行 CPU 下载。
- Base revision `d6b4731d4cec53f90b6afaee5a0f1b77d29979aa`，Fast revision `d2ac12a654f8cafde4cb2e0ae7d5127ce2624939`。

| 缓存 | 文件数 | 精确字节 | 下载校验耗时 |
| --- | ---: | ---: | ---: |
| 共享组件 | 17 | 25,731,612,912 | 38.930s |
| Base 专属 | 16 | 59,464,675,531 | 48.258s |
| Fast 专属 | 30 | 121,466,858,422 | 60.448s |

共 63 文件、206,663,146,865 B（206.66 GB）；三路并行，不是各耗时相加。下载、校验、发布缓存均成功，保留共享 Volume，不重复复制权重。Fast 再验收复用原缓存，没有重新下载。

## 单卡 GPU 真实成功对比

两次成功作业均使用 RTX PRO 6000 Blackwell Server Edition（97,887 MiB，driver 620.70.10），T2V 相同原创苏州园林提示词、`forward1 yaw_left15`、2 段、seed 42，native attention，不量化、不编译。

| 项目 | Base（修复版） | Fast（修复后首次重测） |
| --- | ---: | ---: |
| Transformer 6 shards | 约 40.5s | 高噪声约 53.3s；低噪声约 52.7s |
| UMT5 加载 | 约 9s | 约 6s |
| resident delta 初始化 | 不适用 | 58.201s |
| 原生采样 | 50 + 50 步 | 12 + 6 步 |
| 去噪耗时（两段进度条） | 约 256s + 254s = 510s | 约 22s + 10s = 32s |
| native CLI 含加载、生成、导出 | 613.633s | 291.668s |
| 采样显存峰值 | 53,019 MiB（600 次采样） | 73,841 MiB（284 次采样） |
| 输出帧数 / 时长 | 65 / 4.0625s | 66 / 4.125s |
| H.264 静音 MP4 | 417,777 B | 291,328 B |
| 结论 | **真实 GPU 端到端通过** | **真实 GPU 端到端通过** |

两段去噪合计 Fast 约 **15.9 倍**加速；包含加载和导出的原生 CLI 约 **2.10 倍**加速。Fast 是 18 步的蒸馏路径，不是 100 步 Base 的同质加速；两段去噪仍约 32s，并非 16fps 实时生成。Fast 显存峰值比 Base 高 20,822 MiB（约 20.33 GiB）。两次成功各分配同型号单卡，但不保证同一物理 GPU、相同缓存冷热状态；上述不是账单计费秒数。

Base 的原生相机轨迹有 66 个有限的 3×4 矩阵，按上游 4n+1 RGB 输出契约裁尾为 65 帧；Fast 输出完整 66 帧。两者完整解码均通过、相机数组完全相同（numpy.array_equal 和 SHA-256）、各记录 1 条跨段 RepEncoder history_selection。Fast 记录首段4+8/后续2+4分支路由、18 次实际 forward、3 次 resident 切换。抽查 0/2/4s 帧，两个版本均生成有空间移动的庭院池塘、假山及白墙灰瓦，短片内结构总体连续；T2V 场景有所不同，不能视为相同场景的逐像素画质比较或长程3D一致性证据。

### Fast 原生无损驻留实际验证

原生输出 `fast.resident` 回执给出：

- 976 个基础参数张量全部通过 bitwise 重构校验；lossless_bf16_bit_patterns=true，gpu_only_switch=true，cuda_graph=true。
- 共享 dense 权重 28,525,199,488 B；delta 16,725,753,396 B。分支差异表示为 shared 572、sparse 320、bitmap 84、dense 0；不存在近似量化。
- resident 初始化前后 GPU allocated 从 46,694,620,160 B 到 63,546,402,304 B，reserved after 64,200,114,176 B；setup 58.201s。
- 两支 UCPE 均 all_weights_exact=true，每支保存 1,050,777,600 B；storage BF16、linear compute FP32。

## Fast 首次故障与修复

修复前高噪声 DiT6片读取约230秒，UMT5约24秒。固定源码的 `load_model_adapter` 两处 LoRA 调用未给 `weight_name`；Diffusers 0.37 在 `HF_HUB_OFFLINE=1` 下，即使是本地目录也拒绝猜测文件名，出现：

```text
ValueError: When using the offline mode, you must specify a weight_name.
```

兼容补丁 `offline-local-lora-v1` 仅精确替换两处调用，显式使用官方 `pytorch_lora_weights.safetensors` 和 `local_files_only=True`，保持离线，不修改权重或采样。升级后的 **Base 与 Fast 真实 CPU 预检均通过**，实际读取 Base adapter 及 Fast 双 adapter 的 transformer keys，原生 CUDA 版 Torch 导入和相机转换通过。随后 Base 获得完整视频；Fast 经另行批准的单次重测也完整通过。失败后会在 finally 输出采样显存结果；首次错误时尚未加入此修复，不能取得其显存峰值。

修复提交 `226e002` 后离线回归：**1055 passed，6 skipped，362 subtests**；WorldCrafter 专项 10 passed。

## 产物核验

| 变体 / 文件 | 字节 | SHA-256 |
| --- | ---: | --- |
| Base video.mp4 | 417777 | `23d6e67f10f871ea702417a36e26e2b7ba18b20b921dee6d6496012bf8fb86d2` |
| Base video.json | 4257 | `c0d9ecb32711f4da467e7972902814981a5dd82895a4ba5702ca379b20ee8f20` |
| Fast video.mp4 | 291328 | `05c5b979a9ec43e116a2ab5fb1d85fd070d69a173d771a2f621a32259a44cb06` |
| Fast video.json | 7903 | `0295c49dc5b1a26dde89bb9c5e56e9bb894345a92cb1caa8e3da3488e186483e` |
| 两者 camera.npy | 各 6464 | `ace605f9a70c6f39b96385d80fbea6baceb110350daf828d1348c61b1bdf54cc` |

Volume 运行目录 `/inference/model-results/worldcrafter/wc-base-1228-001/`、`/inference/model-results/worldcrafter/wc-fast-1228-002/` 各存产物及 `receipt.json`。Base 远端回执 916 B，SHA-256 `90412102346176a40bdbb0fe9bb3ec9ab608a5bbafc0045683c9b2019b339150`；Fast 915 B，SHA-256 `c5150b90ee4a0505944a79db60f331e2da4ad5186c547460e1a3d92deba7834e`。本地重新下载双方回执，对三产物哈希、请求指纹、缓存指纹逐一验证一致；MP4 回读、完整解码均通过。

所有本轮 CPU/GPU App 已独立检查处于 stopped；GPU 自有容器和账号级容器均为空，共享模型 Volume 保留。无新增持久部署。Fast 成功作业 App 运行约323秒、Base 成功作业约643秒；均非账单实际GPU计费时间。
