# O-Voxel 材质颜色根因诊断（TRELLIS.2 / BLIP-3D）

日期 2027-01-01。以下实证来自先前已生成的两份机器人 GLB、本地 CPU 和固定输入。没有重新启动 Modal/GPU。新捕获协议是 opt-in 候选，尚未做 CUDA 端到端实测；不改变默认材质或推理步骤。

## 根因证据与可排除因素

同一 1024² RGBA 合成机器人参考图，SHA-256 `1e284ff23629428940c5095cac4dbe8ffa161f748e3c71ecddf6984e01728535`，无半透明像素。执行 pinned TRELLIS / BLIP upstream 源码的前处理函数，二者 DINO 输入的 834² 裁剪 RGB 字节完全一致。原图、裁剪、512² 与 1024² Lanczos 后的非黑前景 RGB 编码亮度中位均为 0.44422588；BLIP 的 Qwen 完整帧也保持该值。因此本例不是 RGBA premultiply、背景或 resize 导致前景变暗。黑底是训练约定，不应盲目换白底。

`tools/ovoxel_surface_audit.py` 直接在实际索引三角面中按局部面积选 250,000 个样点，再以 glTF 原始 UV 和内嵌纹理字节取最近 texel，不使用光照或材质乘数；两份 GLB 的 BaseColorFactor 均为单位 1。以下是编码 RGB 诊断，不是物理 albedo 真值或同像素比较。

| 实际产物 | 表面编码亮度中位 | 暗色 (<0.15) | 暗且 alpha>0.95 | RGB/MR/alpha 六通道接近 0 |
| --- | ---: | ---: | ---: | ---: |
| BLIP-3D，1024 / 2K，192086 面 | 0.13673 | 50.8756% | 50.8756% | 0% |
| TRELLIS.2 Sage，1536 / 4K，1997703 面 | 0.06221 | 63.0660% | 61.6260% | 0.0044% |

GLB SHA-256: BLIP `4145639c8641cf8ccb7d11a31c8ca4ae2de94b6a0c362e4654611f6b3de98571`; TRELLIS `0095f765fd3b0cae28a21452cbc086ee2fc731da74019698583cff3dea8f618d`。实际输出均为 OPAQUE，alpha 此处只是采样线索而非最终透明决定。两个模型不同分辨率、不同几何、不同引擎，不能直接归因于 Sage 或排名。

两路都用 TRELLIS O-Voxel PBR decoder，`raw * 0.5 + 0.5` 后为 RGB / Metallic / Roughness / Alpha 六通道；导出通过 BVH 将简化后的面位置映射至原网格，再稀疏三线性采样、UV 烘焙、Telea 补边。FlexGEMM CUDA 源码对存在的邻居权重归一化；只有完全没有支撑（或极小权重）的查询才接近全 0。因此少量采样失配可制造黑斑，但现有 GLB 大片暗色且 alpha 高的现象不符合单纯全通道丢失。没有旧原始体素或 hit mask，不能证明具体比例或排除局部烘焙问题。新协议用独立 unit probe 实测支撑。

### 上游训练问题，不是通用 gamma 补丁

- [TRELLIS.2 官方 issue #43](https://github.com/microsoft/TRELLIS.2/issues/43)：项目作者明确指出照明与 PBR 属性互相耦合，单幅渲染逆推材质具有固有歧义。旧 Gaussian 表达可直接保留拍摄外观，但失去可重新打光能力。
- [TRELLIS.2 官方 PBR renderer](https://github.com/microsoft/TRELLIS.2/blob/main/trellis2/renderers/pbr_mesh_renderer.py) 在着色前对 baseColor 做约 2.2 次幂解码；[glTF 2.0](https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html) 规定 baseColor RGB 是 sRGB 编码，factor 在线性空间相乘，MR/alpha 线性。因此导出器直接写已编码 RGB 合理；全局再编码会破坏本来正确的材质。
- 训练用 O-Voxel 旧转换器 `o-voxel/src/convert/volumetic_attr.cpp` 的 baseColor 分支先采样 sRGB 字节、再直接乘线性 factor；无纹理的初始值 1 直接乘线性 factor 后亦被当作 sRGB。例：线性 .25 应保存为 .53710，若保存 .25 则被解码为 .050876（低 79.65%）。
- [BLIP-3D 官方训练工具文档](https://github.com/SalesforceAIResearch/BLIP-3D/blob/main/data_toolkit/README.md) 明确记录了这类旧 TRELLIS 数据颜色偏暗/饱和的训练 bug，以及 Blender 持久缓存串色、输入渲染与目标材质失配。其训练工具默认做 `PBR_SRGB_FIX` 并筛除失配样本。我们实际执行 pinned [BLIP-3D patch](https://github.com/SalesforceAIResearch/BLIP-3D/blob/11c74fd38a1370fd15e35e29cda133c8564d1c40/third_party/patches/trellis2-blip3d.patch) 的颜色转换函数：sRGB 字节 204 × 线性 factor .5，错误为 102，正确为 149；alpha 150 保持。无纹理 factor [.25,.5,.8] 转为 [.53710,.73536,.90633]。
- 这是有上游佐证的训练机制，尚不知道 released checkpoint 中受影响的训练样本覆盖率，也不能证明本例全部色差来自它。BLIP 的训练修补与该样本的配色有所改善一致，但并不能消除单图逆渲染的歧义。训练修复不能通过推理阶段补开环境变量代替。

### 原则上真正处理的方向

1. 同一图、固定形状 latent、固定条件和 RNG，比较 native 与 Sage **仅纹理 flow**；先看解码原始 RGB，再看同支持的导出 texel。切换全流程 attention 会同时变更几何，不能隔离原因。
2. 对原始体素采样验证 unit support 和 CPU 独立重放；若缺失支撑确实高，修原网格映射/采样支持，保留真实 alpha。不缺失则不要做全局填色。
3. 若原始预测已暗，选择固定网格官方 TRELLIS texturing 或独立已校验材质模型，并用有实际相机视差的多视图、已知照明、合成真实 albedo 集进行条件/质量 A/B。BLIP 支持 2–4 张无姿态图像（研究/非商业许可需遵守），TRELLIS 单视图不能把多张图片冒充同相机条件。参考图投影不是 albedo 真值，背面/隐蔽面必须另有证据或标为模型预测。
4. 对颜色完全可控的训练数据，正确做 sRGB decode→线性相乘→sRGB encode、关闭跨资产 render persistence、对器件和材质一致性作验收；若重训纹理塔，训练样本和权重应使用一致版本，不能混合固定/未固定体素。

## 新的 opt-in 诊断与复现

在现有 `models/3d-002-trellis2-sage/acceptance.py` / `models/3d-003-blip3d/acceptance.py` 上增加 `--material-diagnostic`，必须执行匹配的 CPU gate 才可 GPU；不带 `--execute` 只是本地 plan。TRELLIS 仅支持原生 O-Voxel 导出（不和 UV 实验叠加），BLIP 仅 PBR。生产默认路径不触发任何捕获。

- TRELLIS 捕获纹理 flow 的原始 shape coords/features、cond/neg_cond、CPU/CUDA RNG、采样参数、结果 tex latent。可重放纹理阶段，不必再生成形状；本次未实施真实 CUDA 重放。
- BLIP 保存 decoder 输入的 coords、shape_raw、tex_raw，便于固定解码 A/B；
- 原始体素和坐标完整捕获上限 384 MiB，超限只记录最多 65,536 个确定性取样及明确标记，不能再做完整独立采样重放；
- 对实际 O-Voxel 原采样结果零修改，另一次同坐标、同通道数 unit probe 记录每个样点实际支撑，明确区分缺失和本来暗的材质；
- 按覆盖 mask 顺序校验 RGB/M/R/alpha 的 pre-inpaint 像素，验证 Telea 未改已覆盖 texel，再读实际 GLB PNG/WebP 某些对应 texel，保存误差、源 SHA、产物 SHA 与尺寸。不能把损失编码或导出误差混同模型输出；
- Python/NumPy 独立 CPU replay 完整体素在同一批实际查询上的稀疏采样，并报告差值，不自称 CUDA bitwise 等价。

```bash
python tools/ovoxel_surface_audit.py robot-blip.glb robot-trellis.glb
python -m runtime.serving.ovoxel_material_diagnostic --raw native-raw-voxels.npz --sample native-sampled-material.npz
```

不能将这次 CPU synthetic 测试报告为真实 inference 成功；它验证原采样返回不改、全部已观测 texel 与 synthetic PNG/WebP GLB 字节正确、缺失/部分支持可分辨、实际 OpenCV Telea、独立 replay、latent 采样输入捕获、参数/形状/错误恢复。真实 GPU capture、实际固定纹理 A/B 和任何质量提升仍需独立有界验收。

另修正 TRELLIS RGBA gate：旧 gate 仅检查非全 255 alpha，而 upstream 裁剪使用 alpha >204。全透明、均匀低透明度或缩放后过小的 foreground 会崩溃，因此提前拒绝这些必败输入；本例原图门禁通过，非本例色差根因。

本地 CPU: 48/48 targeted tests passed (diagnostic, TRELLIS Sage/export, BLIP, GPU profile, native TRELLIS), 两条真入口 dry-plan 使用原参考 SHA 通过，未执行收费命令。
