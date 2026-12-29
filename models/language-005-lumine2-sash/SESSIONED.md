# Lumine2 Sessioned Server / GPU Snapshot 评估

状态：**实验候选，默认禁用；无线上部署、无新 GPU 运行。** 现有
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
  必须先通过 CPU 云端试验验证代理覆盖/去除客户端伪造头；本地模拟不能证明此点。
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

### CPU 云端验收门槛（尚未执行；需要短时独立 App）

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
