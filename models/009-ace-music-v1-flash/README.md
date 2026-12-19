# ACE Music V1 Flash

独立音频插件，复用现有 Modal SDK 调度、结果校验及本地下载，不新增公开 HTTP 服务。

- 模型：[ACE-Music/ACE-Music-V1-Flash](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash)，使用模型卡所列许可证。
- 官方运行时：v0.3.2，PyTorch + vLLM，BF16，RTX PRO 6000（单卡），关闭 DSpark。
- 输入：prompt、lyrics（可选）、duration（秒，1–600）、seed、abc（可选）。
- 输出：FLAC，交付到现有 outputs 目录。暂不支持 Studio 播放、Hugging Face 归档或混音渲染。

在仓库根目录执行：

```powershell
uv run python run.py plan tasks/038-ace-music-demo.json
uv run python models/009-ace-music-v1-flash/download_model.py
```

以上为离线计划与下载预览。确认 Modal 账户与预算后，按项目现有流程准备模型、注册任务并启动仅处理该任务的 worker：

```powershell
uv run python run.py prepare ace-music
uv run python run.py run tasks/038-ace-music-demo.json
uv run python run.py worker --task 038-ace-music-demo
```

首次准备需要构建镜像并下载模型权重；真实 GPU 推理仍需部署验证。生成请求一旦提交且结果不确定，不自动重复提交。
