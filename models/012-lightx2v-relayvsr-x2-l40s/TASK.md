# Native video super-resolution Tasks (SDK-only)

The existing standalone apps and their CLIs stay unchanged. The managed services
`relayvsr.v2v`, `seedvr2.v2v`, and `flashvsr.v2v` use the existing Task scheduler, input CAS, generate_one
submission ledger, result receipt, and Local/HF delivery. Each has a separate Modal app name and pins exact weight revisions plus the
engine commit or Tela archive checksum. Legacy standalone caches under
`/sr-models` and `/comfyui/models` are not automatically a verified shared-cache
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

Use `seedvr2-v2v` for Tela SeedVR2 7B Sharp BF16 x2;
use `flashvsr-v2v` for FlashVSR+ Turbo, restricted to exactly 1920x1080 input
(the existing CLI renders 3840x2176 and crops to 3840x2160).

Input: CFR MP4 only, <=512 MiB, <=100,000 video frames with a declared frame count; verified SHA-256 on frozen import, upload and
worker receipt. FFprobe checks dimensions <=1920x1080 and positive FPS and
duration before inference. Bounded packet PTS demux checks the CFR cadence
(tolerance one stream timebase tick); output frame count must match input.
VFR, unknown packet timestamps/counts or over-limit files are rejected.
No arbitrary file types, no invented resizing.
Output: exactly twice input dimensions, FPS within 0.01, duration within
max(0.1 s, two frames), and the original number of audio tracks. RelayVSR
and FlashVSR+ stream-copy existing source audio; SeedVR2 relies on Tela
for audio preservation, and all current end-to-end fixtures are silent.
Frame cadence (relative to the first PTS) and audio track-count validation
prevent silent frame/track loss; they do not certify audio
content, sync, AAC codec fidelity, full decoding, or all native input sizes.

Both video input and output are consumed as files, not base64 or in-memory
video blobs. Native CLI completion creates no fake HTTP job ID. If submission
is uncertain, no resubmission is attempted. Completed, content-verified
results can be delivered again without running the GPU.

The offline tests exercise actual FFmpeg, planner, SDK ledger, adapters and
result delivery with silent MP4 fixtures; the learned SR subprocess alone
is substituted. GPU image build, real Tela/LightX2V/FlashVSR CUDA execution,
deployed Modal and HF publication have not been tested.

## RelayVSR: optional compiler modes

For the RelayVSR workflow only, set task parameters to
`{"execution_mode":"eager"}` or `{"execution_mode":"cached"}`.
The omitted mode (or `baseline`) keeps upstream compile + warmup unchanged.

- `eager`: upstream warmup and torch.compile disabled; private compiler
  paths are nonpersistent.
- `cached`: upstream warmup disabled, torch.compile enabled on the real
  input, with private TorchInductor, Triton and CUDA cache paths under
  `/tmp/relayvsr-compiler-cache/<identity>`. FX graph caching is enabled.
  A verified compatible seed is restored before inference. A missing or
  invalid seed falls back to ordinary compilation.

The immutable tar+manifest are staged under
`/data/compiler-cache/relayvsr/<identity>/` only after successful validated
inference; the existing result collecting commit publishes them. Restored
seeds are not republished. The seed is strictly bounded (256 MiB, 50k files),
hashed, and restored into private local paths, never edited by compilers
on the shared volume. An exact identity includes the pinned registry
digest and source commit, runtime versions, driver and GPU memory class,
CPU ABI, verified weight fingerprint, compile settings, input dimensions,
FPS, duration, frame count and audio-track count. This conservative
contract does not promise cache reuse between arbitrary lengths or memory
classes. Only restore seeds written by this trusted runtime on the
owner's volume; a checksum is integrity checking, not third-party
authentication.

See [the L40S validation](../../docs/relayvsr-compiler-cache.md) before
choosing a mode. Cached is opt-in: actual cross-container compiler hits
were verified, but the one-second workload did not show end-to-end
latency improvement versus eager.
