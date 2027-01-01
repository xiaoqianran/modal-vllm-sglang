# 3D 单卡 L40S / CPU 导出候选（2027-01-01）

第一阶段为代码、真实 wheel 文件静态审计及本地 CPU 回归。随后用户只批准 Direct3D 1 次 CPU 门禁和 1 次 L40S 真机验收，已成功并释放。**只有 Direct3D 1.1 1536 原生 BF16 精修通过 L40S 验收，另外四条线路尚未申请 L40S GPU。** PRO6000 的既有真实验收见 [记录](3d-acceptance-20270101.md)。

## 不改变权重、精度、质量

| 模型路线 | 原 PRO6000 工作负载 | L40S 计划 | 主存软请求/硬上限 |
|---|---|---|---|
| Direct3D-V3 1.1 | 512→1024→1536，BF16 每段15步，几何 | 已真实验收（下文） | 16/64 GiB |
| Hi3D | BF16，25步/段，1536请求，按原生110000 voxel预算自适应 | 优先验收；保留自适应并记录每段真实分辨率 | 16/96 GiB |
| UltraShape | 32768 latents，50步，1024提取，几何 | 优先验收；CPU构建Cubvh SM89 | 16/96 GiB |
| BLIP-3D | 图生1024，24步/各sampler，双2K PBR | 优先验收 | 16/96 GiB |
| TRELLIS.2（Fast-TRELLIS2 native/Sage） | 1536 cascade，12步，双4K PBR，xatlas | 显存边界，保留 PRO6000 默认；单独明确批准后才试 | 16/64 GiB |

PRO6000 保留 32 GiB 软请求和原硬上限；`--ram-gib 16` 或 `32` 是显式选项。16GiB 不等于实际用量或固定上限；不因显存不足自动降分辨率、量化、减少步数/体素预算、offload 或改 GPU。Direct3D 原生 VMM 在加载前要求物理空闲显存 ≥ 锁定权重字节数+16GiB 激活余量，确保加载后空闲≥16GiB；其余 L40S 候选在新容器要求至少39GiB可用显存。所有路线都验证 GPU 名称/SM89；原生 attention 微型 BF16 测试先于模型加载。待验收真实 1 张卡，GPU 函数 900s、启动 240s 上限；零重试/min0/max1，异常终止和独立释放确认。不是价格硬上限，图像构建、下载和存储单独计费。

## Direct3D：单张 L40S 已真实跑通

代码快照 `dc018de981b73742087ce62b7e8e1bc614b192e0`，CPU 与 GPU 使用同一 `im-wSwb5Na2SCPwh5FE2J3qmF`。CPU 门禁总墙钟81.794s，实际读取已有5文件锁定权重10,806,966,956 B并核验 SHA、已装 Torch/FA2/WGPKernels/SageGP 的 native SASS；未重复下载模型。GPU 实际 NVIDIA L40S / SM89，未限制计算地域（实际地理区未核实）。真实 BF16 SDPA 与 FlashAttention2 小测试成功，最大绝对误差0.00390625；原生VMM全驻留门禁通过（3个 BF16 transformer 和图像编码器均留在GPU，推理驻留门禁未检测到 spill 或所需权重驱逐）。

| 同一 RGBA + 粗 GLB / 同步数与1536 BF16 | RTX PRO6000 历史验收 | NVIDIA L40S 本次 |
| --- | ---: | ---: |
| 初始化 | 19.67s | 8.82s |
| 权重加载 | 15.00s | 9.80s |
| 512→1024→1536，15步/段 | 97.73s | 147.28s |
| GLB 导出 | 0.21s | 0.31s |
| **函数内计时** | **132.79s** | **166.39s** |
| Torch peak allocated / reserved | 16.57 / 18.28GiB | 16.76 / 17.75GiB |
| NVML 整卡采样峰值 | 历史未独立采样 | 18.76GiB |
| 主存 cgroup 样本峰值 | 历史未测 | 22.92GiB |
| 三角面 | 4,000,000 | 4,000,000 |

计时是两次单次冷运行、不同硬件/实际源代码快照；不承诺热推理或统计分位数。L40S 精修比 PRO 慢50.69%，函数总计时长25.31%；按 GPU 秒费乘函数内计时估算为 L40S $0.0920 vs PRO $0.1251（少约26.44%），**不是实际账单**，未计GPU启动/停止、CPU、内存或存储。独立 GPU App 生命周期188s，还不能当作GPU计费秒数，更不能与不同口径历史数据比较。

主存设置16GiB软请求/64GiB硬上限，实际 cgroup 64GiB cap，加载阶段采样峰值16.25GiB、精修22.92GiB、导出19.53GiB；进程 RSS 峰值19.59GiB/HWM19.91GiB。由此证明**16GiB软请求动态扩容真实可行，但16GiB硬上限不足**；cgroup kernel peak 文件未提供，22.92GiB 为200ms采样最大值，非绝对瞬时峰值。没有历史PRO同口径主存指标，因此不能声称本次主存实际费用低多少。

GLB 两者均为原坐标系的几何输出，无PBR。独立回读两份4M面资产、固定各100000个表面采样、无对齐变换，双向相对距离P95 0.5515%/0.5506%，1%内99.855%/99.766%，中心偏移0.3069%，最长边比例0.99952。输出非bit-identical、相似性门禁不是实物 ground truth，也不是纹理或普遍审美质量保证。

CPU App `ap-wbcQaZLP1rzGruPA1eXwDW` 和 GPU App `ap-M8oySIYEyYjRxakFU6wIFW` 均独立确认 stopped、所属容器0。GLB 96,002,028 B，SHA256 `1be7c479aaffe7d8ba1257b0913787199deed7ed42b4aa1972c48a494b413f51`。 [缩减的机器可读真实证据](3d-direct3d-l40s-acceptance.json) 包含输入/产物哈希、所有阶段、权重、CPU SASS门禁、真实GPU冒烟、释放证据及原始回执 SHA。保留默认 PRO6000，明确使用 `--gpu L40S` 选择已验收几何路径。通用 resource profile 的 qualification 仍保守标注候选（不因一条线路成功自动认证其他模型）；此处是唯一实测例外。其他 SM89 选项仍候选、默认禁用。

## 预编译证明和复用

PC2 本地对 8 个锁定哈希的 Linux wheel（591,363,617 bytes）使用 NVIDIA 官方 cuobjdump 13.0.85 检查真实 ELF fatbin；完整证据 [JSON](3d-l40s-wheel-evidence.json)。

- WGPKernels 核心 attention/ops/FP8/INT8，SageGP（含 sm89 split fatbin）、CuMesh _C/_cubvh、FlexGEMM、O-Voxel、nvdiffrast、SageAttention _fused/_qattn_sm89 均观察到 SM89 SASS。
- FlashAttention2.8.3 有 SM80 SASS，Ada 8.9 可使用同 major、较低 minor 二进制；没有精确 SM89 的证据，必须先通过真机小 attention gate（不能以 PTX 或版本号猜测）。
- UltraShape 的 cubvh 没有宣称已有 Ada wheel：复用 CUDA13.0.2 devel 和锁定源码，在 CPU 构建镜像时将 TORCH_CUDA_ARCH_LIST=8.9，而非在 GPU 容器内自行重编。
- CPU 镜像用官方哈希锁定 cuobjdump 检验**实际安装**的 Torch 和必需扩展对象的 native SASS，并将设备、SM、资源契约SHA及检查结果写入 receipt。GPU 必须使用同一架构、有效的 CPU receipt/镜像/权重/输入。Ada 禁止现场 torch C++/CUDA extension 编译；Triton 等动态 shape kernel 仍需实际测量。Direct 实测证明本次原生 attention gate 和全部1536阶段工作，不证明其他模型。
- Model-store V2 及模型权重路径保持不变，SM89 编译缓存单独命名；不复制整份权重、不污染 SM120 缓存。保留已验证的 BF16/原算法；其余候选实际GPU兼容性、完整性和价格需要测试，不因静态二进制存在即声称完成。

## 使用方法：先离线 plan

以下只预演，不申请 Modal。用仓库已有 Python/uv 环境和已授权、匹配图/粗网格。将 PROFILE/WORKSPACE、IMG/PBR 图与 REF/coarse.glb 替换为实际值；生成器使用同一张机器人测试图，精修器使用同一配套 RGBA + 粗GLB，不混作排名。

```powershell
python models/3d-001-wangp-pixal3d/direct3d_geometry.py --phase cpu --gpu L40S --ram-gib 16 --profile PROFILE --workspace WORKSPACE --image REF.png --mesh coarse.glb --run-id direct-ada-cpu --output direct-ada-cpu.json
python -m runtime.refiners3d.cli hi3d --phase plan --gpu L40S --ram-gib 16 --image REF.png --mesh coarse.glb
python -m runtime.refiners3d.cli ultrashape --phase plan --gpu L40S --ram-gib 16 --image REF.png --mesh coarse.glb
python models/3d-003-blip3d/acceptance.py --phase plan --gpu L40S --ram-gib 16 --image IMG.png --resolution 1024 --material pbr
python models/3d-002-trellis2-sage/acceptance.py --phase cpu --gpu L40S --ram-gib 16 --profile PROFILE --workspace WORKSPACE --image IMG.png --run-id trellis-ada-cpu --output trellis-ada-cpu.json --engine sage
```

真正验收只在获得本次账户、成本/许可授权后执行：按各模型既有 README 的 CPU / GPU 指令逐条使用，双方增加同样的 `--gpu L40S --ram-gib 16`。Direct/TRELLIS CPU 先核验现有锁定权重（原下载命令见各自 README）；Hi3D/UltraShape CPU 在缓存存在时添加 `--cached-only`，GPU `--gate`；BLIP 先用现存权重且正确核验 DINO 权利，再 `--phase cpu`，GPU `--cpu-receipt`；Direct/TRELLIS 用 `--preflight`。TRELLIS 明确单选 `--engine sage` 或 `native`，无默认换卡或者自动重试。GPU 任务的日志打印准确 App ID，停止/取消只针对其自身，确认 stopped 与 owned container=0。原有 WanGP TRELLIS.2 入口不变。

## 阶段监控及成本

新 receipt 包含 CPU/GPU 函数内 cgroup RAM current 和 kernel peak、进程 RSS/HWM, 每 200ms 独立采样 NVML device total used VRAM；无法唯一归属设备时明确 unavailable，不能拿 PyTorch allocated/reserved 冒充 NVML 整卡读数。每阶段记录采样最大值，kernel peak/HWM 是生命周期峰值而不是阶段峰值；CPU 有多个进程时以 cgroup 为准。超短突发可能逃过采样。比较实际账单和 warm/cold 各阶段，不以申请 RAM 代替真实峰值。

以 Modal [官方价格](https://modal.com/pricing) 2027-01-01 读数 PRO6000 $0.000942/s、L40S $0.000553/s、CPU $0.0000131/core/s、RAM $0.00000222/GiB/s 为例：
- GPU-only：L40S 耗时在 PRO6000 的 **1.7034 倍**以内才便宜，需用同口径计费时间比较。
- 完整计算：C=计费秒 ×（GPU秒费 + 核数×CPU秒费 + max(请求GiB,实际计费用量GiB)×RAM秒费），另计存储、下载及独立CPU阶段。如果同4核且 PRO 32GiB、L40S 16GiB 到达各自最低计费，阈值约1.6624倍；8核约1.6123倍。若 RAM 实际溢出，各自使用真实用量重算，不套固定比值。
- 16GiB 改为32GiB 仅最低内存费用差额最多 $0.127872/小时；如果实际 ≥32GiB，不因降低软请求而省此差额，且硬上限仍可能触发 OOM。

## TRELLIS.2：CPU 补洞与 GLB 编码移出 GPU 生命周期（实验）

原 Sage 真机导出101.68s，独立 xatlas A/B 发现 Sprint3D UV 虽快但未过材质验收；默认仍用 xatlas，不降精度。此次复用现有 GPU remesh、UV、PBR sample 和保真门禁，**GPU只生成不可变原始几何/UV/像素/mask及拓扑见证 NPZ**，校验 SHA、提交 Volume、返回 `gpu_stage_passed`，先停止并核实释放，再下载数据。CPU无需GPU进程、无 GPU 等待 CPU 子调用。CPU用原有相同 Telea 双通道并行补洞、trimesh GLB 编码和像素/拓扑回读验收，依赖版本必须与 GPU 记录一致。无 pickle、无压缩炸弹，payload 限512MiB；未通过校验不发布。默认现有 GPU 内导出仍保留。

仅在授权测试的 CPU 和 GPU 两阶段各增加 `--engine sage --experiment export-cpu-finish`；GPU 输出 `gpu.json` 及 `gpu.json.release.json`，在同目录下载 `<run-id>-cpu-finish.npz`。在 CPU 环境（先装 receipt 记录的版本）运行：

```powershell
python models/3d-002-trellis2-sage/cpu_finish.py --receipt gpu.json --payload "<run-id>-cpu-finish.npz" --output final.glb --report final.json --compare-sequential
```

本地 CPU **同一合成双三角面、双4K像素、相同掩膜**实验，覆盖率76.5625%，NPZ 117,443,718B，序列化0.113s，读取+SHA+验证0.352s；顺序补洞5.778s→并行2.935s，CPU完整 finalize 8.562s→4.375s，GLB 两次 SHA 都为 `ab5b94ca2f80ac41a71017045fd84d99f290d8b2381ed8f7e77a64293b74813b`，回读双4K PBR逐像素相同、未漏任何面。**合成 CPU 基准不是199万面真实资产或云端 A/B。** 真实 payload 大小/Volume commit/下载耗时可能吃掉收益。下一次以同一真实 mesh/UV/像素对照；只有满足精度、总时长和成本门禁才推广，且价格收益 = 避免GPU计费秒×费率 - 新CPU计费/传输/存储。Direct几何导出历史约0.21s，Hi3D 2.24s，UltraShape5.21s，BLIP约10.68s包含材质，不盲目拆分；先度量。

## 合并回归

执行完整本地 pytest：1409 通过、7 跳过、377 子测试通过、3 失败，95.80s；失败为旧基线已复现的 Ming snapshot_warmup KeyError、MAGI-2/Vidu 同名 benchmark import、Basalt native_trace serialized=True。此次相关八组联合测试102通过/6子测试通过，未发现新3D故障；上述非3D旧问题不在本轮修改范围。真实GPU证据绑定 dc018de，验收文档/测试整合版 7f4861d 未改推理运行代码。
