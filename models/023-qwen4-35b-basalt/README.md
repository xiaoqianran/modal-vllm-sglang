# Qwen4-35B-A3B Basalt 极速档

单人代码/agent 极速档：Basalt v0.11.0 官方预编译二进制直接下载安装
（debian_slim + 二进制包 + uv，不拉取引擎注册表镜像、不编译源码），
官方 NVFP4 单文件模型包，int8 KV，PLE 表锁内存。

- 模型包由 CPU 下载器单独准备到 Volume，GPU 容器只校验不下载。
- 中文写作可把命令加 `--drafter mtp`（中文 MTP 更快，代码 DFlash2 更快）。
- Basalt 为 0.x 快速迭代，版本钉死 v0.11.0，升级前先在测试档验证。
- reasoning_effort 支持 none/low/high/xhigh，默认 xhigh。

```powershell
uv run python models/023-qwen4-35b-basalt/download_model.py            # 离线计划
uv run python models/023-qwen4-35b-basalt/download_model.py --execute  # CPU 下载模型包
uv run modal deploy models/023-qwen4-35b-basalt/app.py
```
