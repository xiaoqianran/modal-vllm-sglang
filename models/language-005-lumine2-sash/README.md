# Lumine2 · 官方 SASH（language-005）

单独状态会话服务，使用 [官方 SASH 源码](https://github.com/LumineResearch/Lumine2/tree/0faaf2ad8dc688fd5b193726e64d4433900103c0/server) 和 [官方原始 checkpoint](https://huggingface.co/LumineResearch/Lumine2/tree/64536d015fde3c5b519b05b314ada4c64beb646f)，不是 vLLM/SGLang/通用聊天模型。Apache-2.0；基于 Qwen3.5-9B（约 9.65B），四个原始 safetensors 约19.31 GB，在引擎启动时由官方引擎执行 FP8 权重量化，FP8 KV、MTP 和两时间尺度记忆保持原生实现。

## 默认配置

- 单 RTX PRO 6000（SM120）；CUDA 13.0.2 devel 官方不可变 amd64 OCI、Python 3.13、PyTorch 2.12.0 cu130、torchvision 0.27.0，官方项目依赖使用 uv 安装。
- 默认 `sash-portable` 使用上游原生 portable SDPA/Triton 与 causal-conv1d Triton 路径，不构建两个 Linux C++ 扩展；SM120 CuTeDSL FP8 paged attention 保留并已通过 GPU 验收。另有 `sash-wheels`（SHA 固定预编译扩展，CPU 和单 PRO6000 真机通过，新部署推荐）和 `sash-source`（官方默认 FA2/causal 源码编译）。官方支持 Ada，但本仓库尚未在 L40S 测试，需明确修改 `gpu` 并单独验证，不自动切换。H100 官方 FA3 路线需要额外 hopper 安装，不作为自动回退；B200/B300 未验证。
- 128K（131072 tokens），FP8 KV，TP=1，Adaptive Thinking，120 帧（约24秒），15 次思考历史，120 步强制思考，10 秒无请求后下一轮重置（官方 API 默认）。模型权重通过统一 modal-benchmark CPU 下载器写入共享 Volume V2；GPU 仅核验并离线加载。
- min_containers=0、max_containers=1，60 秒不使用允许缩容；两 HTTP 输入槽只为并行 health/冲突请求，SASH 原生锁保证仅一个活跃推理。容器退出、服务重启、系统提示变化或 reset 都会丢失会话；不能承诺跨冷启动恢复。部署时先停客户端，新版本用 recreate。
- 原生 Modal Proxy Auth 在容器启动前验证；不设置应用层低强度公共密码。**同一部署只能绑定一个可信游戏客户端/会话**；同一个 workspace token 下多个客户并不隔离。不要加入通用多用户语言网关、媒体队列或批量任务；未来合并该网关必须排除 `stateful_session: true`。若要多客户端，分别隔离服务部署，不共享缓存会话。

## 操作（先计划，后显式执行）

```powershell
uv run python run.py inspect language-005
uv run python run.py inspect language-005 --profile sash-wheels
uv run python run.py deploy language-005 --profile sash-wheels --dry-run
uv run python run.py deploy language-005 --profile sash-source --dry-run
uv run python run.py download language-005                         # 本地下载计划，无云端
uv run python run.py deploy language-005 --dry-run                  # 本地部署计划
# 仅在获准后构建同一镜像并进行纯 CPU imports-only（不加载模型）：
uv run modal run models/language-005-lumine2-sash/preflight.py
# 仅在获准后执行 CPU 下载：
uv run python run.py download language-005 --execute
# 仅在获准后构建部署；recreate 防止滚动升级双会话：
uv run python run.py deploy language-005
```

镜像构建执行官方 `python -m sash.check_install --imports-only`。2026-12-29 已下载并核验 11 文件 (19,326,378,362 B)，唯一一张 RTX PRO 6000 的 portable 真机验收通过，实际首次请求 318.341 ms，12 次热轮 P50 72.607 ms、P95 85.036 ms，峰值 14,915 MiB；这些只是同容器合成图像直接动作延迟，不含公网传输或长思考。另一次单 PRO6000 wheels 验收通过：首轮 269.636 ms、热轮 P50 66.859 ms / P95 76.069 ms，优于这次 portable 样本；两次物理 GPU 不同且输出 token 略有不同，不是严格因果基准。新部署推荐显式选择 `--profile sash-wheels`，原 bare selector 仍保持 portable App 身份。所有测试容器已释放，未部署公网服务。详见 [PACKAGING.md](PACKAGING.md)；源码编译配方的 GPU 速度未验证。

## 实验评估（默认禁用）

[Sessioned Server / GPU Snapshot](SESSIONED.md) 提供独立的单-owner候选与后续验收门槛，不改变已有 profile、官方客户端入口或生产状态；尚未部署候选或启用快照。

## 官方客户端/API

直接用自有 Modal HTTPS 服务 URL，保留官方三条路由：

- GET `/health`：模式、最大上下文、GPU、cache；
- POST `/reset`：重置唯一会话；
- POST `/v1/chat/completions`：每轮 system prompt + 当前 base64 image_url；历史由服务端维护，过去 messages 被忽略；并发 409。SSE 仅在整轮回复通过原生动作格式校验后发送，不承诺 token 实时流。

官方客户端的 `MODEL_API_KEY` 以 Authorization Bearer 发送，Modal 官方 Proxy Auth 接受组合格式 `<wk-ID>.<ws-secret>`。用自己预先创建且允许相应环境的 Proxy Token，通过安全的本地环境变量设置，不把实际密钥写入仓库、URL、代码或日志。

```powershell
$env:MODEL_API_URL = "https://<your-modal-web-endpoint>/v1/chat/completions"
# MODEL_API_KEY 从现有安全环境载入，格式：<wk-ID>.<ws-secret>
# 在用户批准的隔离测试环境运行官方 client；此仓库只接入推理，不自动操作本机键鼠。
```

原生返回动作文本，不当普通生成式聊天或执行任意键鼠命令；客户端按官方协议解析。作为游戏测试先在独立 VM/专用环境且保持人工监督。

参考：[官方安装](https://github.com/LumineResearch/Lumine2/blob/0faaf2ad8dc688fd5b193726e64d4433900103c0/server/docs/INSTALL.md) · [API](https://github.com/LumineResearch/Lumine2/blob/0faaf2ad8dc688fd5b193726e64d4433900103c0/server/docs/API.md) · [Modal Proxy tokens](https://modal.com/docs/guide/webhook-proxy-auth)。
