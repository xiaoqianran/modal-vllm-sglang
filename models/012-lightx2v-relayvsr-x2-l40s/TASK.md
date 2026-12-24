# RelayVSR Task (SDK-only)

The existing standalone app and its CLI stay unchanged. The managed service
`relayvsr.v2v` uses the existing Task scheduler, input CAS, generate_one
submission ledger, result receipt, and Local/HF delivery. It has a separate
Modal app name and pins HF revision and LightX2V commit. The legacy
`/sr-models/relayvsr-x2` cache is not automatically a verified shared-cache
manifest.

Example Task (save as tasks/098-relayvsr.json; input path relative to repository):

~~~json
{
  "version": 1,
  "name": "098-relayvsr",
  "workflow": "relayvsr-v2v",
  "items": [{"id": "001", "video": {"file": "inputs/source.mp4"}}]
}
~~~

`python run.py plan tasks/098-relayvsr.json` is offline. Use existing
Task preparation/submission/delivery commands after model/GPU validation.
An upstream video step's `{"ref":"generate.video"}` can also feed the
video input in a multi-step workflow. No prompt or seed is accepted for
standalone v2v (the backend keeps its existing fixed seed 42). No Studio UI
or HTTP route is advertised.

Input: MP4 only, <=512 MiB; verified SHA-256 on frozen import, upload and
worker receipt. FFprobe checks dimensions <=1920x1080 and positive FPS and
duration before inference. No arbitrary file types, no invented resizing.
Output: exactly twice input dimensions, FPS within 0.01, duration within
max(0.1 s, two frames); existing FFmpeg stream-copy audio mapping uses only
the source audio if present. No promise of full decoder validation or
all input sizes supported by native engine.

Both video input and output are consumed as files, not base64 or in-memory
video blobs. Native CLI completion creates no fake HTTP job ID. If submission
is uncertain, no resubmission is attempted. Completed, content-verified
results can be delivered again without running the GPU.

The offline tests exercise actual FFmpeg, planner, SDK ledger, adapter and
result delivery with a silent MP4 fixture; the learned SR subprocess alone
is substituted. GPU image build, real LightX2V CUDA execution, deployed
Modal and HF publication have not been tested.
