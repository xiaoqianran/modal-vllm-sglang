# Modal HTTP 区域路由

`routing_region` 选择 Function 请求的入口（I/O plane），不是计算容器所在地。
官方 [Region selection](https://modal.com/docs/guide/region-selection) 支持
`us-east`（默认）、`us-west`、`eu-west`、`ap-south`（孟买）。
传统 Function 与 [Modal Server](https://modal.com/docs/guide/servers) 是不同运行时；
Server 的区域枚举不能直接套到 Function。仅区域路由不加价；指定计算 `region`
会产生官方计费乘数（见 [Functions](https://modal.com/docs/guide/functions)）。
即使路由亚洲，GPU 也可能位于其他地区；应记录实际 `MODAL_REGION` 和 `MODAL_CLOUD_PROVIDER`。

## 默认计算位置：全球调度

普通模型（LLM、图像、语音、视频等）、编排和 CPU 下载不传计算 `region`，让 Modal
在全球合适的资源池中选择容器；不要为模拟全球调度而枚举固定区域。按
[官方区域计费](https://modal.com/docs/guide/region-selection)，宽区/窄区固定分别为
1.15×/1.75×，无地域需求时无需承担这项额外成本。仅记录实际运行位置，不把
`MODAL_REGION` 环境变量当作默认放置限制。保留用户明确指定的地域、区域 A/B 和
`routing_region` 请求入口设置；它们不是生产默认计算位置。

许可例外：

- [MiniMax H3](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE) 及
  Singularity 衍生候选有美、欧盟、英、韩地域排除，已有候选限制不得改成自动全球。
- [Vidu S3](https://huggingface.co/GensPI/Vidu-S3/blob/main/LICENSE) 同样排除这些地域；
  专用验收 CPU/GPU 统一沿用已有 `ap-southeast` 计算区域，不做全球回退。
- [HunyuanVideo-Foley](https://huggingface.co/tencent/HunyuanVideo-Foley/blob/main/LICENSE)
  排除欧盟、英国和韩国；计算由 `us-east` 放宽至允许的 `us`，NeuTTS CPU
  仍无地域限制。

计算地域约束不等于完整许可或数据驻留合规。按 [Modal 数据驻留说明](https://modal.com/docs/guide/data-residency)，
普通 Volume、Image 与异步载荷位于美国；涉及美国排除条款的权重/结果不能仅依赖
`region` 确保合规。旧候选的美国持久化缓存和载荷路径应在获得适当授权或改造为
合规数据路径前暂停实际下载与验收；本次没有下载权重、重新部署或启动 GPU。

## Opt-in 部署（独立 LLM HTTP）

在拟创建-而非现有生产 App 的 `model.json` 中明确配置以下三个字段（以 Qwen4 为例）：

```json
{
  "routing_region": "ap-south",
  "app_name": "023-qwen4-35b-basalt-ap-south",
  "endpoint_label": "023-qwen4-35b-basalt-serve-ap-south"
}
```

其他模型、权重、缓存、引擎及鉴权字段保持原样。未设置 `routing_region` 时原有
注册调用完全不变。显式 `us-east` 允许保留原名称，非默认入口要求 App 和端点
同时具有区域后缀，避免尝试修改已发布 Function 的不可变路由属性。
可先 `uv run python run.py inspect language-003` 和
`uv run python run.py deploy language-003 --dry-run` 检查，再明确部署新 App；
不要将生产端点就地替换。新 App 成功后，独立验证原生鉴权及实际 URL，
并明确切换客户端；旧 App 保留，回滚只需切回旧 URL。
本轮未自动部署任何生产模型。

仅支持活跃独立 LLM HTTP 服务。编排 `run_shot`、任务 worker、
媒体 ModelRuntime、批量生成和 CPU 下载等继续使用既有默认路由/SDK：
官方目前限制非 us-east Function 路由下的 SDK 调用为 `.remote()`/`.map()`；
Web Functions 支持 HTTP。不可在使用 `.spawn()` 等调用的共享 Class 上盲改。
超过 2 MiB 的 Function RPC payload 仍经 us-east blob storage，因此区域路由
不能替代大文件传输优化。原生 Proxy Auth 与工作区 Token 策略不因路由改变。

## 验证方法

从同一个客户端对各区域使用同一 CPU、内存、镜像、鉴权方式和请求体，记录首次
端到端请求、持久 HTTP 连接热请求 P50/P95、实际计算位置、容器 ID 与服务端处理时间。
路由变化与容器计算位置变化是不同变量，若实际位置不同，只能将结果视为端到端方案对比。
不采用官方 Server 39ms→6ms 基准代替本项目实测，也不拿主观网络延迟作为 GPU 推理性能。
完成后只停止本次实验 App，并核实所属容器释放；不影响生产部署。


## 2026-12-29 实测：PC2 / Modal SDK 1.7.1

仅 CPU、小 payload 的 `.remote()`，每组 24 个间隔交替热请求，首次同时发起；
四区计算位置均未指定（实际同为 Azure）：

| routing_region | 计算位置 | 首请求 (s) | 热 P50 (ms) | 热 P95 (ms) |
| --- | --- | ---: | ---: | ---: |
| us-east | us-east | 3.300 | 532.45 | 598.30 |
| us-west | us-east | 3.970 | 473.54 | 1139.79 |
| eu-west | ca | 4.247 | 689.89 | 1155.49 |
| ap-south | us-east | 5.890 | 926.65 | 1546.65 |

单个路由也可对比计算位置。固定 `routing_region="ap-south"`，另一组额外设
`region="ap"`（广域计算位置，基础费率 1.15x）：

| 计算配置 | 实际计算位置 | 首请求 (s) | 热 P50 (ms) | 热 P95 (ms) |
| --- | --- | ---: | ---: | ---: |
| 不指定 | us-east | 5.248 | 909.10 | 1367.55 |
| ap | ap-south | 4.826 | 906.50 | 1017.03 |

在此次网络及调度下，孟买路由未降低 SDK 中位延迟，限定 AP 计算只改善约 0.3% 的中位
延迟，P95 降低约 25.6%。小样本尾部有抖动，不能推广到所有 GPU 或客户端。
HTTP 单独验证：PC2 系统代理、PC2 直接连接、已授权 JP 节点均未得到有效 HTTP
响应（首请求读超时）；一次新 App 正式初次 deploy 对照也是默认入口、显式 us-east、
ap-south 三臂均超时。不存在可报告的 HTTP P50/P95，不归因于某一地区，也不将上述
RPC 结果冒充 HTTP。正式生产模型未改变；本轮选择保留原默认并提供显式 opt-in。

复测入口（默认 24 次/臂、临时 CPU App；仅在获授权后运行）：

```bash
uv run python -m benchmarks.modal_routing_rpc --mode routes --output /tmp/routes.json
uv run python -m benchmarks.modal_routing_rpc --mode placement --output /tmp/placement.json
```

Windows 将输出路径改为自己的临时目录。报告含 App ID、源 SHA、实际容器位置和
原始每次耗时；结束后仍需要独立检查 `modal app info <id> --json` 及
`modal container list --app-id <id> --json`。

## PC2 真实 HTTP 复测（2026-12-29）

运行 `python -m benchmarks.region_http`。默认不限制计算位置；按需单独设置
`PROBE_COMPUTE_REGION=us-east` 或 `ap-south` 进行对照。固定计算区会产生区域倍率。
独立临时 CPU App，四入口并行，每组一个首请求、十次热连接、一次无密钥拒绝。
每次运行生成临时 Bearer，不打印密钥。客户端 httpx 不读取系统代理。
本轮复测取得了此前 RPC 实验未取得的 HTTP 数据，不能把两类协议的结果合并。

下表是首请求 / 热 P50 / 热 P95（毫秒，10 个热样本按最近秩取最大值）。
每组 11 次鉴权请求均成功，未授权均返回 401，三次实验后容器均为空。

|路由|计算不限定（实际地区）|固定 us-east|固定 ap-south|
|---|---|---|---|
|us-east|5342 / 498 / 719 (ap-southeast)|3213 / 308.5 / 382|4366 / 481 / 491|
|us-west|3753 / 380 / 410 (us-east)|4331 / 979.5 / 2243|3823 / 447 / 716|
|eu-west|4959 / 274.5 / 284 (eu-west)|3600 / 358.5 / 1151|4061 / 383 / 386|
|ap-south|3665 / 302.5 / 441 (eu-west)|4007 / 537 / 820|3365 / 178.5 / 188|

固定美东组均为 Azure；固定孟买组除 eu-west 入口分配 AWS 外均为 Azure。
这是小响应、无 GPU 的 HTTP 链路测试。保留原服务默认路由；新亚洲服务先测试入口和
计算同区。该开关不改变 R2 的下载链路。

## PC2 的线路选择（2026-12-29）

- **小请求**。计算固定美东时，美东入口热 P50 为 308.5 ms，孟买为 537 ms。计算固定孟买时，美东为 481 ms，孟买为 178.5 ms。保留现有入口，新服务先按实际计算位置选候选区。单改 `routing_region` 无额外区域费。指定计算区域时，宽区域按 1.15 倍、窄区域按 1.75 倍计费。不要把 Modal Server 与 Web Function 的架构差异计入换区收益。
- **视频下载**。本轮 PC2 原生连接使用中国出口（CN）直连 Cloudflare，命中私有 R2 时由 Cloudflare 返回视频，未命中时由 Worker 从 Modal 存储取回。SDK 会话经代理显示美国出口（US），两者当时均接入 LAX。清单请求和回退下载仍可走 SDK。无需全局关闭代理，修改 Function 入口也不会改变这条 R2 线路。
- **稳定性**。未启用 Argo。R2 已有缓存，215,049,011 字节视频每组冷、热各三次，均校验 SHA-256。四路双栈预热后，冷连接首个有效响应头中位数从 3142 降至 2152 ms，整文件冷、热中位速度分别从 21.14、23.17 提至 22.34、25.21 MB/s。最慢一次仅 16.04 MB/s，尚未稳定达到 30–50 MB/s。冷连接指新客户端进程，不能据此推算回源耗时。

详见[媒体下载逐轮数据](cloudflare-media.md)。
