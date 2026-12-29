# Output Delivery（交付策略）

唯一的云端交付协议是当前持久化交付协议，参见 [delivery-v3.md](delivery-v3.md)。

- 新建 HF / both 任务自动选择当前协议；显式旧版本会被拒绝。
- 原始媒体默认不重新编码，默认强制 SHA-256；可显式使用 adaptive_lossless。
- GPU 推理先提交原始媒体及元数据，完成事件仅传递交付 ID。
- 持久化 Outbox 与回执保存在独立的 delivery-store Volume V2，媒体保存在 model-store Volume V2。
- 同一个按需 CPU 媒体池负责原件、缩略图、视频封面及手动补建；原件失败与衍生资产失败独立恢复。
- 不注册周期 Cron；完成事件和任务注册按需唤醒有界恢复，已知失败单次延迟重试。持久化标记和手动扫描保留，不使用常驻 CPU Worker。
- 原始媒体的 SHA-256 验证和远程回读均使用 1 MiB 分块；同一批次尽量复用经过验证的本地快照。
- 本地交付仍是独立目的地，并非旧版云协议。历史作品与回执保留，不重新推理或删除。

部署：

```powershell
uv run modal deploy pipeline/deploy_delivery_v3.py
```

配置 HF Bucket 为 Public，Modal Secret huggingface-secret 中设置 HF_TOKEN；不要将凭据写进任务或 Git。
本地配置 OUTPUT_DELIVERY_PROVIDER=huggingface 时默认将媒体归档到 HF；显式 local 则仅保存本地。新任务注册前校验当前 App、协议、构建版本和 Volume 身份。已有冻结场景不能静默切换交付策略。


## Private HTTP result delivery

The SDK and private media task API use the same Volume artifact receipt (size,
SHA-256, media identity). Existing GET /v1/tasks/{id}/content stays a streaming
download. Opt in to GET /v1/tasks/{id}/delivery to inspect a versioned, verified
receipt and obtain its relative content URL without reading media bytes. Both
routes require Modal proxy authentication in the deployed task ASGI function.
The descriptor grants no independent access and cannot be used as a bearer
credential; the content request must retain its own proxy authentication.
Missing/corrupt historical receipt metadata may return 502 from the descriptor;
the existing authenticated content route is the compatibility fallback.

The current HTTP transport is not Cloudflare accelerated and does not claim
Range support. The existing SDK still selects direct/relay block downloads
locally. The Cloudflare Worker currently accepts individual storage block
tokens; cached block reads use a shared server/client cache credential. Neither
can be exported to arbitrary HTTP callers as a single-file grant. A future
transport requires an opt-in, short-lived artifact-bound capability, verified
independently by the Worker, with strict block identity and size binding. No
new signing key, public grant, storage location, or shared cache credential is
introduced by the descriptor.
