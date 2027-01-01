# Qwen4-35B-A3B Basalt 极速档

单人代码/agent 极速档：Basalt v0.12.0 官方预编译二进制直接下载安装
（debian_slim + 二进制包 + uv，不拉取引擎注册表镜像、不编译源码），
官方 NVFP4 单文件模型包，int8 KV，PLE 表锁内存。

- 模型包由 CPU 下载器单独准备到 Volume，GPU 容器只校验不下载。
- 中文写作可把命令加 `--drafter mtp`（中文 MTP 更快，代码 DFlash2 更快）。
- 上下文使用模型原生上限 `--max-context 1048576`（1M tokens）；int8 KV、最多 4 个活动请求共享 KV 池，不保证四路同时满长。
- Basalt 为 0.x 快速迭代，版本钉死 v0.12.0，使用官方签名清单与固定 SHA-256；已保留旧推理参数及权重缓存，新版本尚未完成 GPU 验收。
- reasoning_effort 支持 none/low/high/xhigh，实际部署默认 high。

```powershell
uv run python models/language-003-qwen4-35b-basalt/download_model.py            # 离线计划
uv run python models/language-003-qwen4-35b-basalt/download_model.py --execute  # CPU 下载模型包
uv run modal deploy models/language-003-qwen4-35b-basalt/app.py
```

## API 鉴权

Basalt 使用 Modal Secret `qwen4-shared-api-key`（包含 `LLM_API_KEY`）。
客户端使用 `Authorization: Bearer <API_KEY>`，不需要 Modal Proxy Token。
请在 Modal 中创建该 Secret 后再部署，密钥不要写入仓库。
