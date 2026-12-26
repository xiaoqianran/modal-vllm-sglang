# Qwen4-35B-A3B SGLang 主档

并发与长上下文档：SGLang 1.0.1 预编译 wheel 直接安装（debian_slim +
uv，不拉取引擎注册表镜像），RadixArk NVFP4 权重 + DFlash2 草稿，
PLE 表放 GPU，`flashinfer_cutlass` MoE，BF16 KV。

- 权重与草稿由 CPU 下载器单独准备到 Volume，GPU 容器只校验不下载。
- JIT/autotune 缓存放 Volume 的 `engine-cache/`，首次启动编译后复用。
- 上下文 262144；KV 池约 772K。要单个 1M 请求需改 PLE 放内存的变体。
- reasoning_effort 关思考传 `off`；tool/reasoning parser 均为 `qwen4`。

```powershell
uv run python models/022-qwen4-35b-sglang/download_model.py            # 离线计划
uv run python models/022-qwen4-35b-sglang/download_model.py --execute  # CPU 下载权重
uv run modal deploy models/022-qwen4-35b-sglang/app.py
```
