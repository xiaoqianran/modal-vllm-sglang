# WorldCrafter RTX PRO 6000 学术研究验收（2026-12-28）

仅学术研究，按上游许可，不建立持久服务。两个变体各批准一次单卡 GPU，均已执行，无自动重试。

## 环境与 CPU 下载

- 上游源码 `01b36b305bd69269dc3c4c9b77b0339c26cc52e5`，原生 uv lock、Python 3.11、PyTorch 2.10.0+cu128、CUDA 12.8、Diffusers 0.37.0、Triton 3.6.0。
- Modal SDK 1.7.1，modal-benchmark 1.5.3，Volume V2，三个独立清单并行 CPU 下载。
- Base revision `d6b4731d4cec53f90b6afaee5a0f1b77d29979aa`，Fast revision `d2ac12a654f8cafde4cb2e0ae7d5127ce2624939`。

| 缓存 | 文件数 | 精确字节 | 下载校验耗时 |
| --- | ---: | ---: | ---: |
| 共享组件 | 17 | 25,731,612,912 | 38.930s |
| Base 专属 | 16 | 59,464,675,531 | 48.258s |
| Fast 专属 | 30 | 121,466,858,422 | 60.448s |

共 63 文件、206,663,146,865 B（206.66 GB）；三路并行，不是各耗时相加。下载、校验、发布缓存均成功，保留共享 Volume，不重复复制权重。

## GPU 结果

两次均以 RTX PRO 6000 Blackwell Server Edition 为目标，T2V 相同原创苏州园林提示词、`forward1 yaw_left15`、2 段、seed 42，native attention，不量化、不编译。

| 项目 | Base（修复版） | Fast（修复前） |
| --- | --- | --- |
| 实际 GPU | RTX PRO 6000 Blackwell Server Edition，97,887 MiB | RTX PRO 6000（原生函数已运行） |
| Transformer 首套 6 shards | 约 40.5s | 约 230s |
| UMT5 加载 | 约 9s | 约 24s |
| 生成 | 两段各 50 步，约 256s + 254s | 未进入生成 |
| native CLI 含加载、生成、导出 | 613.633s | 失败，无完整耗时比较 |
| 采样显存峰值 | 53,019 MiB（600 次采样） | 未获得完整采样回执 |
| 输出 | H.264 MP4，640×384、16 fps、65 帧、4.0625s、417,777 B | 无 |
| 结论 | **真实 GPU 端到端通过** | **首次 GPU 失败；离线适配修复后 CPU 通过，GPU 待另行批准** |

Base 的原生相机轨迹有 66 个有限的 3×4 矩阵。按上游 Base 4n+1 RGB 输出契约裁尾为 65 帧，完整解码通过；原生 JSON 记录 1 条跨段 RepEncoder history_selection。单次短片不能证明长程世界一致性；Fast 无视频，因此不能比较二者画质或生成速度。Base 与 Fast 不同 shard SHA，不应把启动耗时差直接归于同一物理卡或相同文件缓存。上述不是账单计费秒数。

## Fast 故障与修复

固定源码的 `load_model_adapter` 原来两处 LoRA 调用未给 `weight_name`；Diffusers 0.37 在 `HF_HUB_OFFLINE=1` 下，即使是本地目录也拒绝猜测文件名，出现：

```text
ValueError: When using the offline mode, you must specify a weight_name.
```

兼容补丁 `offline-local-lora-v1` 仅精确替换两处调用，显式使用官方 `pytorch_lora_weights.safetensors` 和 `local_files_only=True`，保持离线，不修改权重或采样。升级后的 **Base 与 Fast 真实 CPU 预检均通过**，实际读取 Base adapter 及 Fast 双 adapter 的 transformer keys，且原生 CUDA 版 Torch 导入和相机转换通过。随后 Base GPU 获得完整视频。Fast 未进行第二次 GPU 分配。失败后也会在日志输出采样显存结果，避免丢失失败阶段数据。

## 产物核验

| 文件 | 字节 | SHA-256 |
| --- | ---: | --- |
| video.mp4 | 417777 | `23d6e67f10f871ea702417a36e26e2b7ba18b20b921dee6d6496012bf8fb86d2` |
| video.json | 4257 | `c0d9ecb32711f4da467e7972902814981a5dd82895a4ba5702ca379b20ee8f20` |
| camera.npy | 6464 | `ace605f9a70c6f39b96385d80fbea6baceb110350daf828d1348c61b1bdf54cc` |

Volume 运行目录 `/inference/model-results/worldcrafter/wc-base-1228-001/` 保存以上产物及 `receipt.json`。远端 receipt.json 916 B，SHA-256 `90412102346176a40bdbb0fe9bb3ec9ab608a5bbafc0045683c9b2019b339150`。本地重新下载回执并与本地结果核对三份产物 SHA、请求指纹和缓存指纹，全部一致；产物回读字节及完整解码均验证通过。所有本次 CPU/GPU App 已独立检查处于 stopped，两次 GPU 自有容器和账号容器均为空，共享模型 Volume 保留。无新增持久部署。

修复提交 `226e002` 后离线回归：**1055 passed，6 skipped，362 subtests**；WorldCrafter 专项 10 passed。
