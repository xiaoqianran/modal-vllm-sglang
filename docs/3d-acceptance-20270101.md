# 单卡 3D 验收 · 2027-01-01

本轮授权私人非商用、显式单卡测试，不是线上部署。实际成功的五条都是 NVIDIA RTX PRO 6000 Blackwell Server Edition（SM120），引擎为原生 WanGP / Fast-TRELLIS2 / BLIP / UltraShape；仓库名不代表这些模型由 vLLM 或 SGLang 执行。一次 GPU 验收不等于跨样本画质排名、稳态吞吐、生产许可证或碰撞可靠性。全部本轮测试 App 已独立核实 stopped 且所属容器为 0。

## 实测阶段与产物

| 路线 | 实际配置 | 加载 / 推理 / 导出（秒） | 峰值 Torch allocated（GiB） | GLB 三角面 |
| --- | --- | --- | ---: | ---: |
| 3d-001 Direct3D-V3 1.1 | BF16，512→1024→1536，15步/段，几何 | 15.00 / 97.73 / 0.21 | 16.57 | 4,000,000 |
| 3d-002 TRELLIS.2 Sage | 1536 cascade，12步，双4K PBR，xatlas | 55.41 / 117.39 / 101.68 | 37.45 | 1,997,703 |
| 3d-003 BLIP-3D v1.1 | 1024，24步/各sampler，双2K PBR | 49.73 / 81.77+22.13 decode / 10.68 | 23.28 | 192,086 |
| 3d-004 Hi3D v1.0 | BF16 DiT + SDPA，512→1024→请求1536（实际1456），25步/段，几何 | 10.28 / 243.11 / 2.24 | 13.22 | 1,999,999 |
| 3d-005 UltraShape 1.0 | 32768 latents，50步，1024提取，几何 | 14.66 / 162.83 / 5.21 | 14.78 | 6,546,468 |

时间口径并不完全一致。Direct3D 函数实测总计132.79s（包括19.67s会话初始化）；TRELLIS 函数总计278.11s，实际38201个 tokens、Sage调用990次；BLIP 远程调用墙钟173.19s（其中QA0.07s、写入提交0.77s，实际 NVML 200ms采样峰28.95GiB）；Hi3D 另有3.15s提交阶段，四项阶段合计258.785s（不是包含GPU调度和启动的端到端墙钟）；UltraShape 另有2.40s提交阶段，未记录可直接等同于上述墙钟口径的总时长。Torch分配峰值不是整卡显存。无需为此虚构系统峰值或计费账单。

两组输入不同，几何精修器不与独立生图/生网格生成器混作排行榜：

- BLIP、TRELLIS：同一原创透明 1024² 机器人图，SHA-256 `1e284ff23629428940c5095cac4dbe8ffa161f748e3c71ecddf6984e01728535`。
- Direct3D、UltraShape、Hi3D：同一配套粗GLB（1,465,080面），SHA-256 `e91d3836f418f03b7c43977b72dd2d2ed5ac282f4c2c245adf88ee0480e80dbb`；同一 986×1161 RGBA参考图，SHA-256 `ccfa824dc676397132973ede5799a04205a38c96cf021c73d450ad3b686c42d7`。Direct3D 和 Hi3D native坐标系保留；UltraShape明确逆归一化后保留输入轴与尺度，框架检查不代表精确几何匹配。

## 证据及版本边界

| 路线 | GPU真实代码快照 | 产物字节数 | GLB SHA256 | 已释放 App |
| --- | --- | ---: | --- | --- |
| Direct3D | `1cdc645` | 96000252 | `2ab0c417d1bdebaff72a582b6fb24a63911903a87056be4e63e52d1f555e1677` | `ap-Dam9eNNGwYBYCkxcjED9Fu` |
| TRELLIS.2 Sage | `bd31436` | 131991380 | `0095f765fd3b0cae28a21452cbc086ee2fc731da74019698583cff3dea8f618d` | `ap-Prr8x326fmxA3xkI4wymA1` |
| BLIP | `b5fe898` | 6996932 | `4145639c8641cf8ccb7d11a31c8ca4ae2de94b6a0c362e4654611f6b3de98571` | `ap-fJzYa1qugA9CLlP5EM9yC3` |
| Hi3D | `177971a` | 36138796 | `8b5b5fd1a7b7f6a979d3fd9d96fc85ea836af25380de1241e02e5431674785e2` | `ap-d8Lt9AgjDBQRlbEtGd17cJ` |
| UltraShape | `cf6501e` | 117829812 | `a2eaf2e958a8ee7bf225a6fbe2530d5276ef5f8b161cdf8e7f5b0b52e7250332` | `ap-JVWIPhNi6WRTLECS1RXWyA` |

UltraShape 同时完成 PLY（124375675 B，SHA256 `fade3eefea20f1bab528708cff3879b17408d75df98e933792f7983443ce6aab`）。GPU本身成功且已释放，随后本地控制器因缺少 modal-benchmark transfer 失败。独立验收从原 FunctionCall 恢复远端回执并下载原GLB/PLY核对SHA；未为恢复重复申请GPU。整合版本新增付费前客户端依赖检查、先持久化远端成功回执再下载；**必须使用新代码重新取得CPU门禁，不能把历史 GPU 结果当作新客户端修补后重测。**

Hi3D App `ap-hp59P3tOokZ8Updq8FxVrp` 在图像编码时遇到 WanGP 原生 `_attention` KeyError，未完成生成，及时停止并确认容器清零。修复 `c412e08` 使用原生 `attention_shared_state(default_attention="sdpa")`，已通过离线针对性回归。用户另行批准仅一次真实单卡重测，随后 `177971a` 的缓存权重 CPU 门禁通过（66.12s，完整复核8625667000 B，无重复下载或镜像重建；真正的 `sage_staged/pay_attention` CPU 路径与 Torch SDPA 数值一致，状态退出时恢复）。GPU App `ap-d8Lt9AgjDBQRlbEtGd17cJ` 成功产出几何，已核实 stopped 和零容器。

- **分辨率口径：** 1536 是最高请求档。实际第三段在 192³ 网格遇到 110000 体素预算（前一段输出 6,797,386 面），WanGP 自适应收缩至 182³ 结构网格，即实际 1456³ 表面网格。三段各完成25/25步；最后恢复了69,833个来自粗网格的细薄三角面，再按原设定简化至1,999,999面。没有宣称实际1536³推理。
- **显存与回读：** PyTorch 峰值allocated 13.22GiB、reserved 17.59GiB（不是 NVML整卡读数）。产物1,011,500顶点；GLB/PLY 坐标和三角索引一致，PLY为38138210 B、SHA256 `c9587b5479ccf562ec55c5e3640952bc18a476e2d70857b78e63e10f5c6e0bce`。输入框架检查中心漂移比例0.009758、最长边比例0.981700，非几何精度保证。
- **边界：** 几何输出、无 PBR；默认服务清单未改变，仍为独立验收候选，不自动开启。

整合进一步调整目录：BLIP 原 `3d-004-blip3d` → `3d-003-blip3d`，Hi3D 原 `3d-005-hi3d` → `3d-004-hi3d`，UltraShape 原 `3d-006-ultrashape` → `3d-005-ultrashape`。保留历史快照和 BLIP 原 App/cache service 身份，移动不改变采样、权重或许可。TRELLIS 两个实现仍同属 3d-002，未把本地重复/untracked候选发布为新家族。原有生产服务及所有默认引擎不变。Kandinsky3D 不在此仓库此次验收范围内。

## 合并回归

在隔离工作区进行了全仓库离线回归：集成版 **1393 通过 / 10 跳过 / 3 失败**（377 个子测试通过），额外安装了CPU几何验证的可选依赖。原始远端基线 `82c95cd` 在另一个干净工作区复现了相同三个旧问题（Ming缺少 `snapshot_warmup`、MAGI-2与Vidu同名benchmark导入、Basalt既有serialized声明），另有四个WanGP同名acceptance导入失败。新实现将WanGP公共预检与镜像改为唯一模块名，解决这四项。实际输入的五条新CLI离线预演通过；生产服务清单 `run.py list` 与基线逐字一致。后续收尾的可选依赖提示单独在有/无该依赖的两套本地环境复核；没有新增云端任务。旧的三项非3D故障不在本轮修改范围内。

## 后续 L40S 真机验收

仅 Direct3D 1536 BF16：同一输入/15步每段/400万面，NVIDIA L40S SM89 函数内166.39s，精修147.28s，NVML采样峰值18.76GiB、cgroup采样峰值22.92GiB，16GiB软请求动态至64GiB cap内。CPU/GPU App 均停止、所属容器0。[完整对照与证据](3d-l40s-candidates.md)。PRO6000保留默认；其余四条 L40S 路线没有启动GPU。
