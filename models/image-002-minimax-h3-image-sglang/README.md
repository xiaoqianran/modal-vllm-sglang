# MiniMax H3 Image

SGLang；独立下载 image 与 encoder，固定 6 步，默认 2048×1152（2k 长边，16:9）。 模型参数、资源与启动命令统一写在 model.json。
模型目录只保留 app.py 和 download_model.py 两个操作入口，业务任务统一交给 orchestration。

从仓库根目录执行：

```powershell
# 离线校验
uv run python run.py plan tasks/005-minimax-image-demo.json
# CPU 准备新 Volume 的权重，然后部署
uv run python models/image-002-minimax-h3-image-sglang/download_model.py --execute
uv run python -m modal deploy models/image-002-minimax-h3-image-sglang/app.py
# 此自检会启动 GPU，但不生成媒体
uv run python run.py check-deployment minimax
# 终端一保持 worker 运行
uv run python run.py worker
# 终端二登记任务，立即返回；以后还可随时追加其他 Task
uv run python run.py run tasks/005-minimax-image-demo.json
uv run python run.py status outputs/005-minimax-image-demo/001-main
uv run python run.py resume outputs/005-minimax-image-demo/001-main
```

run 没有同步/异步开关，统一异步登记；worker 才提交实际 GPU 推理。
同模型的 SDK 推理串行，不同模型容器可重叠工作。每个模型最多一个 GPU 容器，空闲窗口 30 秒。
结果先写入 modal-vllm-sglang Volume，再独立下载到 outputs/<project>/<scene>/。
同模型排队通常复用热容器，不能保证容器永不回收或多客户端严格 FIFO。

首尾帧组合参考 [Task 006](../tasks/006-moss-pika-demo.json)，图片不经本地电脑回传给视频模型。
新 Volume 不会自动包含旧盘权重；空盘使用普通准备命令，同盘旧清单才使用 --migrate-only。
CPU 下载器默认仅输出计划，--execute --check-only 校验现有缓存，
--execute --migrate-only 迁移同盘已有旧清单；统一入口不支持旧版 --refresh。
原生 wheel 镜像已通过 1024x1024、6 步真实生图及 PNG/哈希校验；GPU 快照恢复和完整生产性能仍需部署前验收。
详见 [统一工作流说明](../../docs/workflow-runner.md) 与 [根目录说明](../../README.md)。

GPU 服务当前为 4 vCPU、32 GiB RAM、RTX PRO 6000；32 GiB 是待验证配置，不代表实测峰值。
下载使用 modal-benchmark 轻量 CPU Worker，尺寸校验位于 models/image-002-minimax-h3-image-sglang/model_impl/params.py。
