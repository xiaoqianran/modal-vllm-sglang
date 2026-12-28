# Qwen-Image-2.1 · vLLM-Omni

复用 024 原已准备的权重与 ready 缓存，RTX PRO 6000 BF16，40 步。真实 GPU 已验证文生图、透明 RGBA 及单参考编辑。默认仍选 024；本次 vLLM 冷启动加首图更快，SGLang 热编辑和普通热图更快。

```sh
uv run python run.py inspect 024 --profile vllm
uv run python run.py deploy 024 --profile vllm --dry-run
```

[完整真机数据、比较边界与选择建议](../../docs/multimodal-024-027.md#双引擎真机对照2026-12-27)。以上命令只预览配置，不启动 GPU。
