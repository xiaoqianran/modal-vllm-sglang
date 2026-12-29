# Lumine2 Sessioned Server / GPU Snapshot 评估

状态：**实验候选，默认禁用；已完成真实 CPU 会话安全门槛，无生产部署、无新 GPU 运行。** 现有
`sash-portable` / `sash-wheels` / `sash-source` 和 `run.py`
入口完全不变。新部署继续推荐已真实验收的 wheels direct HTTP 配方。

## 为什么不能只加 @modal.sessioned()

[Modal Sticky Sessions](https://modal.com/docs/guide/sticky-sessions) 支持 WebSocket/HTTP
请求在会话存活期间绑定同一容器；原生 Server 在没有就绪容器时可返回 503，
会话创建请求可排队至多五分钟。Sessioned Server 的并发单位是活跃会话，
而非单次 HTTP 请求。默认最大会话数不是我们可接受的并发数。Proxy Token
用于建立/终止会话；访客请求携带专用 `Modal-Authorization: Bearer <session-token>`。
平台向容器请求提供 `X-Modal-Server-Session-Id`。普通 Native ProxyAuth
使用的 `Authorization: Bearer <proxy-token>` 并不能代替它。

[Lumine2 固定上游 server.py](https://github.com/LumineResearch/Lumine2/blob/0faaf2ad8dc688fd5b193726e64d4433900103c0/server/sash/server.py)
明确是一进程对应一个游戏实例。全局 `_state` / `_executor` /
`_context_compact_pool` 共享，HTTP 请求有单槽锁。`SessionState.reset()`
不重置 `total_turns`、`last_request_ts`，`/health` 还返回累计行为、
KV 和上下文统计。故仅在 session 转移时调用 /reset 不足以证明多租户隔离。
当前官方客户端只支持 MODEL_API_KEY 的普通 Authorization Bearer，
尚无 Modal 专用 session header 或 session lifecycle，不能将现有客户端直接指向本候选。

## 独立候选

- `sessioned_candidate.py` 仅独立显式入口，不加 catalog/profile，不进入通用 LLM gateway。
- 使用同一已通过真机的 wheels 配方、GPU、模型 pin 与 Volume V2。
  候选 GPU 读取模型缓存的挂载设为只读，启动前仍核对完整 inventory；
  实际只读兼容性须在后续独立验收确认。
- 使用 [Modal Server](https://modal.com/docs/guide/servers) 原生
  `@app.server` 和 `@modal.sessioned()`；仅 1 个容器、1 个活跃会话、
  0 常驻容器、默认认证开启、禁止容器访问其他 Modal 资源。
  Server port readiness 不发送伪造 session 的 health 请求；进程启动退出可提前失败。
- `ExclusiveSessionGuard` 是同一原生 SASH FastAPI app 的 ASGI middleware，
  不是转发进程或第二个推理引擎。`/health`、`/reset`、`/v1/chat/completions`
  其余语义和原生 SSE/409 并发保护不变；未知路由和 WebSocket 拒绝。
  缺失、歧义重复、非法会话头拒绝，不绑定 owner。第一次有效注入 ID
  在进程内锁定所有者，别的 session 一律 409，reset/idle 不解除绑定；
  不向其他 owner 暴露请求或健康状态。不会把 session token、owner
  ID 或游戏历史打进守卫日志。
- **此守卫信任已认证的 Modal Sessioned ingress 注入的 ID，不是独立认证机制。**
  若绕过 ingress 直接访问进程，任意请求头不具备身份认证能力。
  已通过下方 CPU 云端试验验证代理覆盖客户端伪造头；本地模拟不能证明此点。
- **旧 session 结束不表示容器被销毁**：Modal 可能将下一 session 分配给旧容器。
  旧容器永远拒绝新 owner；下一 session 可能已经成功建立却收取 409。
  这是安全优于可用性的明确取舍，不是可自动复用的多用户产品。
  等待并确认旧容器释放或使用独立 App/隔离的 create/recreate 流程后才能承接新 owner；
  不应不断重试、清除绑定或自动重新提交。Sticky Session idle timeout 与 SASH
  原 10 秒模型空闲 reset 是两个不同机制，前者并不保留后者已重置的 KV。
- 未来多用户设计应先建立可验证的每 owner 独立引擎进程/容器及销毁语义，
  或由官方 SASH 提供可验证的隔离状态池；不能简单增加 max_concurrency。

PC2 离线检查（不使用 Modal 登录和 GPU）：

```powershell
uv run python -m pytest -q tests/test_lumine_session_candidate.py tests/test_lumine2_sash.py tests/test_lumine_wheel_recipe.py
$env:LUMINE_SESSIONED_EXPERIMENT='1'
uv run python -c "import runpy; d=runpy.run_path('models/language-005-lumine2-sash/sessioned_candidate.py'); print(type(d['SessionedSash']).__name__)"
Remove-Item Env:LUMINE_SESSIONED_EXPERIMENT
```

PC2 本轮使用真 SDK 1.7.1 + modal-benchmark 1.5.6，26/26 离线测试通过；
真实本地 SDK 注册返回 `modal.Server`，未 hydrate/deploy；原 wheels
`run.py deploy language-005 --profile sash-wheels --dry-run` 仍指向原 app.py 并使用 recreate。

仅在完成下文 CPU 云端验收且用户单独批准 GPU 后，才允许使用此候选文件
进行隔离、短时、显式部署（不同 App 名称，recreate，保留原 direct App）。
在授权客户端中用官方 SDK `Server.from_name(...).sessions.start(idle_timeout=...)`，
以结果 session token 设置 `Modal-Authorization` 请求头，完成后以
`server.sessions.terminate(token)` 终止。**不打印 token，也不把 Proxy Token
或会话 token 写入代码、URL、日志；不使用不安全的本地转发来适配旧客户端。**
此处不提供自动分配 GPU 的 CLI 路径。

### CPU 云端验收门槛（已通过；短时独立 App）

先使用完全合成的状态 ASGI fixture 加同一 middleware，CPU-only
Sessioned Server，min=0、max=1、max_concurrency=1、独立唯一 App。
用真实 SDK/Proxy Token 建立 A，首请求附伪造 X-Modal-Server-Session-Id：
必须被代理移除/覆盖或被守卫拒绝；随后真实 A 请求成功。
重复头、header 无 token、错误 token 必须不能访问状态。A 写入合成状态；
带 A token 的请求不能通过伪造 header 切换 owner；B 使用自己的 token
也不得访问 A 状态（持有 A token 本身就代表 A，必须妥善保管）。终止 A 后建立 B，若容器复用则三路 409，若全新容器则
初始状态为空；A 的已终止 token 必须被拒绝。验证 native client headers
与 SDK session lifecycle，记录 503/429/超时和重连语义。
始终终止 session、停止独立 App 并独立核验 owned containers=[]。
CPU 试验通过后才考虑单卡真实 SASH 的合成帧回归以及只读挂载，
不能把离线 ASGI unit tests 说成 Proxy Auth 或真实会话路由验收。

## GPU Snapshot：保留 off

[Modal Memory Snapshots](https://modal.com/docs/guide/memory-snapshots) 只会在已部署
App 创建；GPU memory snapshot 仍是 Alpha，经常每种 GPU 需 2–3 个宿主覆盖。
仅权重读取占主导的启动可能更慢；捕获时显存搬到主存，可能引发 RAM 峰值。
SASH warmup 中涉及 CUDA Graph、Triton/CuTeDSL JIT、FP8 KV arena、线程池及
原生子进程，不能把 `enable_memory_snapshot=True` 当成无改动加速开关。
当前 `stateful_session:true` validator 也明确拒绝 snapshot。
保持原 `memory_snapshot: off` 和候选 `enable_memory_snapshot=False`。

后续独立、获批的单 PRO6000 实验须：

1. 先拆出模型初始化到 pre-snapshot 阶段，确保尚无任何真实 session、
   用户历史、认证凭据、活动 SSE、挂起线程/推理或可复用 owner 标识；
   必要时采用官方支持的 CPU snap=True/init GPU snap=False 方案先测。
2. 核对 native subprocess/CUDA Graph/driver 兼容性，明确 checkpoint 只在
   初始化后、接收请求前完成；如果必须改动上游，不直接覆盖已验收配方。
   Volume 变化不触发 snapshot 失效，因此模型 revision 和 cache fingerprint
   改变时显式使用新部署版本；不能跨模型/SM/容器版本套用快照。
3. 记录首次捕获与真实新容器 restore 的日志证据（不得把首次 run 当 restore），
   与同 GPU、同模型、同 profile、同合成输入的 cold 对照。
   分开记录权重读取、JIT/预热、CPU RAM/VRAM 峰值、restore、首请求及热 P50/P95。
4. 至少验证原生 health/动作/SSE/state reset/并发 409 与 owner 新鲜性，
   匹配既有验收的请求语义。不能出现跨 owner 或旧 session 恢复状态；
   真正缩短 GPU 计费窗口且无质量/稳定性回归才讨论启用，不默认切换。

## 合并边界

本候选独立分支以已验收 Lumine feature 为基线，不盲目覆盖最新 main。
截至评估，远程 main 无 `pipeline/language_api.py`；PC2 用户工作树中
存在尚未跟踪的该文件，发现逻辑仅检查 `kind == "llm"`，没有
`stateful_session` 排除。**集成前**必须在最终语言网关中改成
`if spec.get("kind") != "llm" or spec.get("stateful_session"): continue`
并测试三个 SASH profile 均不可被通用 gateway 发现或提交任务。
旧 feature 的 orchestration SDK / provisioner 已排除；未改动用户未提交文件。

### 2026-12-29 阶段6 预检结果：云端阻塞（未部署）

PC2 当前 profile 确认 `zhangchenzer`、SDK 1.7.1；针对该 profile 的 App、Container、main Proxy Token 三次独立只读查询均返回 `Could not connect to the Modal server`。HTTPS 官方 API 收到 envoy HTTP 响应，但不证明 SDK/gRPC 可用；进程没有 HTTP_PROXY/HTTPS_PROXY/ALL_PROXY/MODAL_SERVER_URL 配置。本次没有修改代理、没有切换账户或搬运凭据。PC1 当前为 zhiyuqqq 且没有 zhangchenzer profile；已登录的 AU 节点当前为 seachenxyt 且没有该 profile；其余在线 Nexus 节点无 Modal CLI，CNB/Lightning 离线。

实际 SDK 1.7.1 源码确认 `sessions.start` 和 `terminate` 使用底层 Function 的短时鉴权 token，无需另行创建长期 Proxy Token，返回的 session token 仅用于实际会话请求。不应输出该 token。候选没有部署，没有新增 App、CPU 或 GPU；账户已有资源因控制面查询失败而未知，不宣称其为空。

新增 `tools/lumine_session_cpu_probe.py` 与 `tools/lumine_session_cpu_client.py` 供控制面恢复后复验：唯一 App 环境变量、真实 protected Sessioned Server、同一 guard、合成状态，无模型或 GPU。部署和 client 执行均须显式，先检查实际账户资源及 SDK 版本，后执行并在 finally/外层清理该 App；若 token 建立超时或失败，也须按唯一 App ID 停止并核实容器。测试结果只记录状态码、合成布尔验证，不打印 token 或 session ID。客户端对真实 start/get_url/terminate 有界等待，HTTP 时间限制；不是自动 GPU 或常驻服务脚本。未进行真实云端协议验证，阶段6安全门槛仍未通过，不能据此继续阶段5/4。

### 阶段6 最终恢复与真实结果（09:41 北京时间）

官方 SDK1.7.1 实际控制 RPC 异常链为 ConnectionError → ImportError → ModuleNotFoundError；
TLS 1.3/ALPN h2 握手成功。使用已存在 Windows 系统代理配置，仅在当前命令进程设置
HTTP_PROXY/HTTPS_PROXY，加装官方 api-proxy-support extra 后只读 App 查询恢复；
未修改系统代理或凭据。首次查询全账户容器为空、已有生产 Apps 不动。
临时进程 UTF8 输出解决 Windows GBK 编码错误。四个独立 CPU App 均已停止：

| App ID | 结果 |
|---|---|
| ap-ocEIdZhTX9SFCfrKyQIYOO | Windows CLI GBK 编码错误，未部署 server，停止且 owned=[] |
| ap-ObI3Wl4jPjl6RMRwsieZX1 | 真实 HTTP401，remote hydrate 未收到本地 env，停止且 owned=[] |
| ap-PgiewGflQknT4uZTVE939x | 真实 HTTP401，remote hydrate 把全局 PartialFunction 当类实例化报错，停止且 owned=[] |
| ap-Vy9kKpAZTcwgdGWNKksLYF | **真实 CPU 10/10**，已停止；owned=[]、account=[] |

关键修复：远端模块必须保留原始可实例化 class；只在本地 registration 执行
`app.server(...)(modal.sessioned()(Probe))`。不能在全局 class 上单独使用
`@modal.sessioned()` 并在 remote import 跳过 app.server 包装，否则 SDK hydration
会收到不可调用 PartialFunction。同一问题已在真实 GPU 候选 factory/entrypoint 修复；
单独测试 remote import 仅返回原始类，local 真 SDK 注册成功。

成功 App 使用 0.125 CPU/256MiB/1 container/1 active session、真实 SDK flash auth，
server info `authenticated=true, is_sessioned=true`，09:40:34 部署，09:40:47 ready，
09:41:10 stopped（之后独立查证终态、owned 与 account 均空）。
[真实客户端结果](sessioned-cpu-acceptance.json)，SHA256
`2009fb3b542a5e50c568b10ecec17b602dc26c704db6567cc6c84b602645e1f1`。
无 token 401；首次伪造 ID 被 Proxy 覆盖、200 且与真实 session ID 一致；重复头
200 且代理注入 ID 一致；只有伪造头 401；错误 token 401；A 写入合成状态、重连
同一容器均200；终止 A 后旧 token404；B 建立独立 token 后请求409，未获取旧状态。
使用真实网络/SDK会话路由，原始结果不含 token/session ID。B 409 记录的是 HTTP 状态，
未额外保存响应体；不是多租户生产验收。此次只使用 CPU，不加载权重、没有 GPU；
真实模型只读挂载、正式 SASH GPU 会话和快照仍需各自独立批准与实测。

## 阶段5：真实 Function 队列与 Sessioned SASH 单 GPU（部分通过，当前停用）

### 原生 Function 与 Server 分工

独立 CPU Function App ap-p6h9IGjrWNryjFXIv7g79r 的三个任务分别使用
`spawn()`、可恢复 call ID、真实 `get()`；返回值 SHA 均正确，真实 per-call
日志回执在有界等待后均找到，结果顺序 1→2→0，提交到完成耗时 3.047/3.469/3.516s。
[真实队列结果](stage5-cpu-queue.json)。首次立即读 tail 导致日志未到齐，被修正为
结果完成先判定、日志传播独立等待，不把日志当成完成依据。后续 CPU 预检同时指出
SASH engine 不是纯 CPU import-safe：原生源码要求 MODEL_PATH，然后 engine.py:266
创建 CUDA tensor；故正式 CPU 检查只验证原生 wheel imports、源码 AST、raw class、只读缓存。
独立最终 CPU App ap-TKEYG8R8FVyVIwMjjn1mms 通过：Python3.13.17、Torch2.12.0+cu130、
FA2/causal-conv1d 真实 native import，gpu_visible=false，完整权重 inventory 0.247s，
指纹与之前验收一致。详见 [CPU预检](stage5-cpu-preflight.json)。全部 CPU App 已停止，
owned/account containers=[]。Function 是独立异步任务队列；Sessioned Server 是人工/游戏实时
请求的持久进程，与 CPU Function 的合成任务耗时不作跨协议 A/B 比较。

### 唯一真实 GPU Sessioned Server

App ap-oajQHbMlPwimaYscmEXd9w，container ta-01MAZQQW7KZP7Q399WRFSRYZ7R，
同一 RTX PRO6000 Blackwell Server Edition，97,887MiB、driver620.70.10、SM120、
官方 SASH FA2/FP8 KV、原始 checkpoint，原生只读挂载通过。部署 6.603s、
session start→ready 96.521s、原生 engine port ready 85.834s、warmup42.15s；
峰值 nvidia-smi 采样 14,835MiB。一次 session.start，watchdog 在前启动，最终只观察
一个GPU container，无平台替换或主动重试。09:48:01 创建、09:48:07部署、09:49:49 ready、
09:50:10 drained、09:50:13 stopped，随后独立核验 stopped、owned=[]、account=[]。
无 token401、health200、首 SSE 合成动作合法、12/12 JSON 热动作合法，
同一 session 13轮历史和 KV cache 保持，原生上游解析函数实际验证动作字符串；没有键鼠执行。

| 指标 | 真实结果 |
|---|---:|
| 首 SSE HTTP headers | 646.11ms |
| 首 SSE body 可见 / 全部响应 | 1864.54 / 1864.67ms |
| 12 热公网 HTTP 请求 P50/P95 | 431.23 / 438.78ms |
| 服务原生 server_total_ms P50/P95 | 63.647 / 73.11ms |

公网客户端经 PC2 已有系统代理，SSE在原生完整动作校验后发送，首body不是真正token TTFT，
公网和容器内的已有 direct P50 66.86ms 不是同路径 A/B。按照 [官方费率](https://modal.com/pricing)
RTX PRO6000 $0.000942/s，用整个 App 从创建到stop的132s作为保守GPU时长包络，
GPU本身估计不超过约$0.124（不含CPU/RAM、区域、网络或其他费用；并非实际账单）。
不以 ready 的 container start_time 当成计费开始。

### 未通过 / 尚未验证：确定重叠与 reset

公网两请求并发尝试得到200+200，均为合法动作。不能将其宣称为原生并发409通过，
亦不能直接认定锁失效。源 commit 0faaf2a 的 server.py:1965–2012 先读取完整body并解析；
2014才非阻塞 acquire request slot；非SSE 2227–2229在 finally释放，SSE 2039–2041在
生成器 finally释放。两公网请求 body_receive 分别198.317/180.998ms，而 engine total
61.501/65.740ms；日志秒级时间戳 [01:50:00] 两 sequential turn14/15、KV4679→4949，
不足以证明两个 acquire 同时发生。实际严格脚本遇并发判定失败即退出，未执行显式reset、
旧token拒绝回读；finally 成功调用 session terminate，再停止App。CPU stage6已验证旧token404
和 B 新session409，GPU本轮不创建B以避免第二次GPU分配。当前阶段5是**部分通过**，不是正式上线许可。

后续测试改进（本轮已离线验证，无额外GPU）：CPU ASGI fixture 使用真实 ExclusiveSessionGuard
+ native-like 非阻塞锁模拟，A持锁后发出明确事件，直到B返回才允许A释放；保证已持锁条件下
B409、A200，验证客户端调度可控而非盲猜重叠，但不是 GPU native 锁的新增真机证据。
后续获准的 GPU test 应在同容器增加仅验收用的内部 loopback 观察点（不暴露公众路由），
等待原生锁已持有并保持到第二请求完成，或利用测试专用可控 barrier 在 native inference
worker 持锁窗口协调第二请求；记录每次 lock acquire/release 单调时钟、请求ID、状态码。
简单手动持锁可验证 native 拒绝路径，不等同真实并发推理；若要实际两次推理重叠，
必须同时证实A正在推理。测试脚本已将公共并发结果、reset、token回读分开，未观察409也继续其他
独立检查，但总体仍不判通过。新增请求ID和客户端 submit/complete 时间用于下一次诊断。
不自动重试GPU，快照仍关闭，阶段4未执行；公开客户端和已有3个profile不变。

原始资料（合成输入、无凭据，以下为实际PC2原件SHA256）：
- [CPU队列](stage5-cpu-queue.json) 954e399a51210d763d304af37b7e57d600c4cbe5098fcdd599a0b6f95d769780
- [CPU预检](stage5-cpu-preflight.json) 222b6b6807c1e64003c8f35f5cac73b7c95294e2040e082549424e190c63ebaf
- [GPU结果](stage5-gpu-acceptance.json) 69fce4e057e8f7c8b991b19cfe617aa8ceb562020f515125253acc787596f472
- [GPU监控](stage5-gpu-watch.jsonl) 661be8cde86b68ad683c0312f0f4a37f5a27f3ce53771fce27736084eecb494
- [GPU原生日志](stage5-gpu.log) 1fa37bc4c84f30da302934c1dbad8c855cce8552308207882d42cdf993703bef

GPU结果原件包含实际严格并发门禁失败，随后改进版测试客户端未重新在GPU运行，不能将
改进脚本当成本轮执行程序或声称reset/终止token回读已验证。

## 阶段5补测：19/19真实通过（2026-12-29，独立App已停止）

一次明确获准的 RTX PRO6000 补测，保留首次失败证据。为避免偶然网络调度造成
200+200，增加仅验收、默认禁用的 `LUMINE_NATIVE_OVERLAP_PROBE=1`。
新独立 App 名为 `lumine2-sash-sessioned-overlap-acceptance`，未改变现有直连、
wheels、portable、source 或通常 Sessioned Server 候选；没有额外公网路由。
在真实原生 A 请求取得原始 `_request_slot_lock` 后、原生 predecode 之前，
测试 hook 以同一代理注入的 owner、相同真实请求体调用同一个原生 ASGI endpoint
作为 B。真实 guard 和原生非阻塞 acquire 均未替换；B返回后A继续正常推理。
内部探针3s有界，不修改锁或释放路径；输出只记录状态、错误detail、单调时钟，
不记录token/session ID、图片或凭据。只在合成验收请求ID触发一次。
这是确定持锁时的 native admission 机制实证，不是两路GPU同时解码，
也不是两个独立公网请求的端到端调度测试。

- 本地29/29（含同一 probe 的 ASGI fixture，A200/B409、B不进入 predecode）。
- 实际远程 CPU预检 ap-Cyvq6gV6ZUvgE7pH0zXBoP：Python3.13.17、Torch2.12+cu130、
  两个预编译扩展真实 import、GPU不可见、完整缓存指纹一致；pin中原生 acquire
  位于2014行，predecode 2019/2055，探针模块成功 import。CPU App已停止。
- 实际 GPU App ap-OkqnvGmVPO794PrLNEL4vW，唯一 container
  ta-01MAZREFV4B4FVRHRRSDG819ZR；RTX PRO6000 Blackwell 97,887MiB、
  driver620.70.10、FA2/FP8 KV、同源码/权重pin，read-only缓存 fingerprint
  a931ddf75b301b2ca34896ce971403676a9e694c84f6dcc26e53731c3c7cf6da。
- 真实SDK启动1次、HTTP session bearer 实际请求，无token401、首SSE合法、
  12/12热JSON动作、同session状态持续13轮/KV4413；A持锁期间B真实409
  （原生 detail=Model inference slot is busy），锁前后均true；
  同进程单调时间119760374116→119760768089ns，观察窗口0.393973ms，
  A200且上游解析函数判定动作合法，原生实际turn14后KV4683。
- 独立 POST /reset 返回200，health KV0/episode_turns0/cached_turns0，
  native日志 source=api；全生命周期 total_turns 14仍在，故绝不把reset当跨用户隔离。
  终止session后重新HTTP访问旧token404。未启动第二GPU session，
  跨owner B拒绝仍由阶段6真实CPU证据支持。普通长期Proxy Bearer key
  与这里的短时session token不同，本补测不读取或使用长期key。
- App10:00:11创建，10:02:57 stopped，owned=[] account=[] 独立查证。
  峰值14927MiB，最终shutdown日志与采样一致。watchdog未发现替换容器或错误。
  GPU保守时长包络166s×$0.000942/s≈$0.1564，仅GPU费用推算，并非实际账单。
  未进行快照，未更新生产。

| 指标 | 本次实证 |
|---|---:|
| 部署（Modal报告） | 6.987s |
| SDK session start→ready | 122.325s |
| 原生engine port ready | 109.842s |
| 原生warmup（257 specializations） | 46.96s |
| 首SSE headers / body / total | 481.835 / 771.737 / 771.926ms |
| 12热公网HTTP P50/P95 | 392.435 / 413.735ms |
| 原生server_total P50/P95 | 63.561 / 73.793ms |
| post-warmup JIT compiles / new specializations | 0 / 0 |

首SSE body仍不代表token TTFT；热延迟经PC2已有代理，不作与容器内direct延迟的因果A/B。
本次阶段5门禁全部通过，但依然是独立单owner候选，不是多用户生产服务。
阶段4 GPU Snapshot 需独立批准和真正新容器恢复证据；无快照默认保持不变。

原始PC2证据SHA256：
- [远程CPU预检](stage5-overlap-cpu-preflight.json) 098b5f08c5335543224830e723abc6549ac5a5a8310a2a1df859386c91f573d5
- [GPU客户端19/19](stage5-overlap-acceptance.json) 051121db1361b67ac71f98a7a8bfb688fa4ef15c4b9a1ea932578c829a56c16c
- [GPU单容器watchdog](stage5-overlap-watch.jsonl) 13ed4c0bc1af9eda5cc2548a5392996be527dc39185009fb71b2c4cd1dc497a0
- [原生GPU日志和shutdown](stage5-overlap-gpu.log) f000bbaf7f3331f086b139a2fed80a6cf29059d8ca6feee161371e2fb0cb27f1

## 阶段4：单卡GPU Snapshot候选（部分通过，未证明快照持久化/恢复）

官方 [Memory Snapshots](https://modal.com/docs/guide/memory-snapshots)、
[Server vLLM示例](https://modal.com/docs/examples/vllm_low_latency) 及本地SDK1.7.1
实际签名确认 Server 接受 enable_memory_snapshot 与 experimental_options GPU开关，
并有官方子进程 Server 生命周期示例。但该示例的 sleep/wake 会卸载部分权重并清理KV，
SASH没有同等已验证的接口，不能直接套用。GPU snapshot仍Alpha。

本项目独立 `snapshot_candidate.py` 仅显式
`LUMINE_GPU_SNAPSHOT_EXPERIMENT=1` 时注册，保留现有所有默认 profile
memory_snapshot=off，独立App max1/min0/scale-down5s，single RTX-PRO-6000、
readonly model-store volume，4CPU/32GiB requested（无hard memory limit）、startup240s。
官方SASH源与权重pin不变，增加官方建议的 TORCHINDUCTOR_COMPILE_THREADS=1。
不改原生engine或kernel，不新增HTTP端点，也不把测试候选纳入model catalog。
CPU-only test在Windows本地32/32通过，实际Modal Linux CPU preflight ap-Bcd2AfvbAkSx7HxO82kZkx
确认 pipe真实握手和释放、非pristine拒绝、超时清理、两wheel原生import、
raw class、原生hook AST顺序、完整权重指纹，未分配GPU，App已停。

### 安全屏障设计

原生子进程运行原始 server.main()，只拦截最终 uvicorn.run 的调用。
`snap=True` 原生init/warmup结束后，检查 native KV/episode/total/history均0、
无业务输入/owner/token、无compaction线程、原生锁未持有；父端实际端口探测确认无listener，
采样监控线程已停止，再通过两个匿名进程pipe阻塞在私有初始化屏障。
`snap=False` 启动全新监控、释放屏障，再次断言pristine、刷新GPU身份并安装fresh owner guard、
原生HTTP才开始监听。原生锁没有替换、测试重叠probe仍只限合成验收。
全程无长期外部API凭据，无实际游戏操作。捕获的是模型及合成warmup，不是实际请求数据。
父端初始化超时160s、子端等待240s，post-listen20s，SDK会话235s，最多两次顺序分配，
watchdog跟踪精确容器ID并立即停止意外替换。

### 实际第1次（仅一次GPU）

App ap-GemUjUCbWrjftdxp6rbd15，容器 ta-01MAZRYMX1WXAFVS6Q6HJQJSVR。
GPU RTX PRO6000 Blackwell 97887MiB，driver620.70.10，SM120，
同样FP8 KV/131072上下文/19.33GB原权重，cache指纹 a931ddf7...；
原生峰值14830MiB，CPU cgroup v2值在该Modal容器不可见（null），不编造CPU峰值。
全新owner计数为0、首SSE、12热JSON、13轮同session历史、确定原生409、
POST reset且KV/episode/cached turns归零、旧token404，**20/20真实GPU检查通过**。
native B在A持锁窗口0.290140ms内返回真实409，A继续正常输出200。

| 指标 | 无快照基线1 | 无快照基线2 | 本次snapshot配置第1次 |
|---|---:|---:|---:|
| SDK session start→ready | 96.521s | 122.325s | 142.349s |
| 原生启动/预checkpoint初始化 | 85.834s (port) | 109.842s (port) | 98.119s (pre) |
| 原生warmup | 42.15s | 46.96s | 41.73s |
| post-hook→port | — | — | 0.277s |
| 首SSE headers / body / total | 646/1865/1865ms | 482/772/772ms | 1015/1277/1277ms |
| 热公网HTTP P50/P95 | 431/439ms | 392/414ms | 588/1086ms |
| 原生server_total P50/P95 | 63.647/73.11ms | 63.561/73.793ms | 64.728/70.390ms |

上述不是同物理GPU因果A/B，公网含PC2的已有代理链路；SSE首body不是token TTFT。
平台日志10:09:32显示 **Creating GPU memory snapshot for Function.**，
10:11:16 native_pre_checkpoint通过，10:11:45 post_ready，约29s中间间隔并非
精确GPU snapshot capture duration。问题是日志始终没有官方完成记录
`Snapshot created. Restoring Function from memory snapshot.`。
使用官方SDK/CLI内置的只读 TaskGetInfo RPC（CLI container stop预检使用同一RPC）
查询精确已终止任务，仅提取元数据：结束SUCCESS、exit0，但 startup enum
`TASK_SNAPSHOT_BEHAVIOR_UNSPECIFIED`。不能据此确认快照已有可复用持久产物。
完整container --all --timestamps 日志结论一致。故严格禁止第二次GPU请求，
没有新容器restore或冷启动提速实证；只确认该配置下真实安全原生功能。
**结论：阶段4部分通过，生产snapshot仍off，不推荐据此启用。**

App10:09:03创建，10:12:22 stopped，SDK程序刚stop时查询显示stopping，
随后独立CLI复查为stopped，owned=[] account=[]，唯一GPU，无替换。
199s App包络×官方GPU费率0.000942/s≈$0.1875（非实际账单，不含CPU/RAM/区域费用）。
没有第二GPU分配，不停止其他生产App。

下一次若获独立批准，脚本已改为在第1次真实功能和屏障通过后先等待旧容器释放，
保持原部署存活，最多3次读取确切container完整日志+SDK TaskGetInfo startup行为：
要求明确capture完成日志，或历史startup=SNAPSHOT且terminal SUCCESS并已结束。
否则停App、不再分配。第2次仅在相同部署、不同真实container ID且旧owner已释放时开始，
要求实际RESTORE证据且没有pre-hook重跑、完整fresh owner功能再验；遇正常重新初始化就停止，
不将二次capture当restore。该改进仅本地检查、没有再次GPU运行。
用户后续明确只用官方CLI/SDK，不依赖浏览器或网页。
CPU peak若平台指标仍不可见，可设计单独的cgroup v1/v2及process RSS抽样（不能代表平台snapshot
offload内存），但这轮没有足够证据填写CPU峰值。

原始PC2证据（SHA256）：
- CPU [预检](stage4-cpu-preflight.json) 59a49206d50fcd14ab9daF83dDb01727ad491a536d055874c7bf0389f8d3ef26
- GPU [客户端20/20](stage4-capture.json) 15d6f35963531f80718969e332355562282d342b4faae29674d2cb4f8fa421fc
- GPU [最初门禁日志](stage4-capture-native.log) 5a449e0597804983f0af824e73b0e62dc380aea2ee8c4ea5219f08808350f712
- GPU [最终日志](stage4-capture-final.log) 7bb1210fe017bb021f67d482fd87f3e58b5119abd831e652876f8120aba39a12
- GPU [完整带时间日志](stage4-container-all.log) 614bc798f4d213e03de6386ba4869f52d6dea8575b8cf3240f834913430ab99b
- GPU [watchdog](stage4-capture-watch.jsonl) 055cac4254df850efb470e3908551f0f435347bf28e96ca14cddbfab7fa011e1
- 原始 [停止时summary](stage4-summary.json) 34cfef069fe27279fa1d276c5db98c5e34b26dbbfafcc7afcdc4629df8890c98
- SDK [历史startup metadata](stage4-task-info.json) b18bf563519b2eb13c4e189579769b702eab95145cb3ce540c2f0fc9d437a1f3
- CLI [独立终态复核](stage4-terminal.json) e67342ce0369eb147c6627b319d610f3497deb79657f2f07c0ab22428406f231
