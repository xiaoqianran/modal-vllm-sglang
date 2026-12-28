# 016 · Ideogram 4.6 dev · Tela

独立 Modal SDK/CLI 入口，固定 Tela v0.5.26、INT8 DiT/文本编码器、Flux.2 VAE、L40S，按 checkpoint 自动识别 Ideogram family。支持文生图（不限固定比例）、多参考图编辑、canvas 图生图、白色编辑/黑色保留/灰色柔化的 PNG 蒙版重绘（白/黑以 RGB 亮度判断，不读取 alpha），snapback 与可选 FaceFix。每次调用使用独立 run_id、输出 PNG、日志、SHA-256 回执。独立 CLI 渠道，尚未接入 Studio/通用 Task API，未实测其冷启动或画质。

## 准备（显式执行、CPU-only）

本模型仓库是 HF gated，必须由用户本人审阅并接受 [模型许可](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-Comfy) 后，用已有已授权 Modal Secret `huggingface-secret`（字段 `HF_TOKEN`）下载。无需也不应向运行时提交 token。未接受时拒绝下载，不自动绕过。固定 revision `d93b2476272e07ca999f8931ed950b7d8691c2ac`，3 文件共 19,275,226,958 字节，CPU 检查 LFS SHA-256 后写入版本化缓存的 prepared.json；推理只读回执及大小，不在 GPU 中重复下载或扫描权重。

```powershell
modal run models/image-004-ideogram-4.6-dev-tela/download_model.py
```

## 推理

以下均为个人授权后运行的命令示例，默认单 L40S、1 台、无重试，不建立常驻服务，不自动下载权重。单次 CLI 运行包括模型加载，不能对照上游 warm-serve 数字宣称性能。

```powershell
modal run models/image-004-ideogram-4.6-dev-tela/app.py --prompt 'Minimalist poster reading TELA' --size 1024x1024 --seed 42
modal run models/image-004-ideogram-4.6-dev-tela/app.py --prompt 'Replace the jacket, keep background' --references 'photo.png'
modal run models/image-004-ideogram-4.6-dev-tela/app.py --prompt 'Combine the outfit and background from the references' --references 'person.png|outfit.png|courtyard.png' --no-snapback --size 1024x1280
modal run models/image-004-ideogram-4.6-dev-tela/app.py --prompt 'Replace white-masked area with flowers' --canvas 'photo.png' --mask 'mask.png' --denoise 0.9 --mask-feather 20
modal run models/image-004-ideogram-4.6-dev-tela/app.py --prompt 'Restyle the canvas in watercolor' --canvas 'photo.png' --denoise 0.6
```

- `--size` 留空，T2I 默认 1024×1024；参考图模式由第一张参考图决定尺寸（snapback 保持同尺寸时生效）。显式尺寸为 16 倍数，最小 256、最大 8192/边，面积不超过 16.7MP、宽高比不超过 6:1。参考图总 token 上限 20480。
- 输入静态 PNG/JPEG/WebP；参考图列表以 `|` 分隔并保持顺序；单张 32MiB、总输入 128MiB；蒙版必须是 PNG 且与 canvas 同尺寸。支持 `--facefix`，但需要 canvas+mask。
- SDK 函数 `render_image(run_id, prompt, size="", seed=42, steps=12, reference_names=None, canvas_name="", mask_name="", snapback=True, denoise=1.0, mask_feather=0, facefix=False)`，run_id 必须是 32 位小写 hex；输入由调用方事先放到 `model-store/inference/ideogram-4.6-dev-tela/<run_id>/`，以 basename 指定。输出在同目录 `output.png`、`render.log` 与 `receipt.json`，SDK 返回 JSON-compatible receipt。默认 CLI 读回 sha256 匹配后写入本地 `outputs/016-ideogram-4.6-dev-tela/`。
- 输出验证不代表画质/保留像素等真实 GPU 验证，HF 许可仍待本人确认。

上游依据：[v0.5.26 模型指南](https://github.com/sfumato-ai/tela/blob/v0.5.26/skills/tela/models/ideogram-4.6.md) · [v0.5.26 CLI](https://github.com/sfumato-ai/tela/blob/v0.5.26/docs/cli.md) · [固定 release](https://github.com/sfumato-ai/tela/releases/tag/v0.5.26)。Tela 仍属 beta，许可见 [BUSL](https://github.com/sfumato-ai/tela/blob/v0.5.26/LICENSE)。
