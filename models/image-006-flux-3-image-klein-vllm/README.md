# FLUX.3 Image Klein · vLLM-Omni

复用 025 原已准备的权重与 ready 缓存，L40S BF16，16 步，无 CFG/PUP。真实 GPU 已验证文生图、单参考编辑及三次重复热图；默认仍选 025 Auto，有连续热推理需求也可选 034 Resident。

```sh
uv run python run.py inspect 025 --profile vllm
uv run python run.py deploy 025 --profile vllm --dry-run
```

[完整真机数据、比较边界与选择建议](../../docs/multimodal-024-027.md#双引擎真机对照2026-12-27)。以上命令只预览配置，不启动 GPU。
