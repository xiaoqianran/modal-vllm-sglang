# FLUX.3 Image Klein · SGLang Resident

复用 025 原已准备的权重与 ready 缓存，L40S BF16，16 步，仅调整全组件 GPU 驻留。真实 GPU 已验证生成和编辑与 Auto 的 PNG SHA256 一致；批量调用时可选，默认 Auto 不变。

```sh
uv run python run.py inspect 025 --profile sglang-resident
uv run python run.py deploy 025 --profile sglang-resident --dry-run
```

[完整真机数据、比较边界与选择建议](../../docs/multimodal-024-027.md#双引擎真机对照2026-12-27)。以上命令只预览配置，不启动 GPU。
