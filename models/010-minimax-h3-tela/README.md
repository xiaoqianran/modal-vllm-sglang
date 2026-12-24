# 010 · MiniMax H3 / Tela

**两个入口，两个不同的 App 名称。** `app.py` 是原有独立视频/图片实验与 benchmark（`010-minimax-h3-tela`）；`model.json` 是统一任务服务（`010-minimax-h3-tela-image-task`），只声明 RTX PRO 6000、INT8 DiT + BF16 编码器、2048×1152 文生图。没有声明改图、视频或 SR 工作流。无需另起 Studio 或 HTTP 后端。

## 离线检查（不启动 Modal）

```sh
python run.py plan tasks/041-minimax-tela-smoke.json
python tools/download_models.py models/010-minimax-h3-tela/model.json
```

`minimax-tela.t2i` 会被现有 Task 和 Studio 的在线模型目录发现。HTTP 在网关移除用于任务标识的 HF 仓库名：引擎已绑定启动时的 checkpoint。仅转发一个 PNG 的固定参数；加载就绪用 Tela 的 `/readyz` 而非进程存活状态。

## 部署边界

- 统一准备流程的两份 HF snapshot 均固定 revision，只选择 checkpoint、VAE、编码器文件；引擎包固定 Tela v0.5.25 和 SHA-256。共享缓存位于 model-store V2 的 `/inference` 子目录（容器内 `/data`），不会去覆盖旧 standalone 的 `/volume/comfyui`。
- **同一个卷不等于自动复用同一文件。** 若只有旧 ComfyUI 路径、没有统一缓存指纹，首次显式准备可能再次下载大型权重。先检查匹配 revision 的共享 snapshot；已有原生 HF snapshot 可用 `tools/attach_shared_model.py` 的现有流程核实后挂接。不要复制、移动或删除旧权重来冒充已验证缓存。
- 真正准备与部署是显式的 `python run.py prepare minimax-tela`，会使用云资源；只有需要运行时才执行。随后使用原有 `run`、`worker`、`resume` 和交付策略（local / huggingface / both）。仅在配置里出现不代表已经部署或 GPU 验收。
- 核准上游 [Tela 使用许可](https://github.com/sfumato-ai/tela/blob/v0.5.25/LICENSE) 和模型条款后再开放托管服务。本配置仍使用项目的私有代理认证。
- 011–013 超分接受视频文件，不是 prompt→视频；当前不在创作工作流内。以后接入应先建立带类型与校验的视频输入、分辨率边界和可恢复交付契约，不把视频伪装成参考图片。
