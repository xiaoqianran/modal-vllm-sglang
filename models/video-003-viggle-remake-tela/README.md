# 019 · Viggle Remake (Tela v0.5.26)

Standalone Modal video-to-video renderer for user-supplied guide video and character-sheet/painted-keyframe images. It does not register a text-to-video or OpenAI-compatible endpoint.

- **swap:** character sheet replacement (also accepts pinned keyframes).
- **edit:** video editing with the distinct official six-step edit sigma schedule.
- Both use the official Viggle INT8 merged checkpoint and common H3 INT8 text encoder/video VAE and FP32 audio VAE. Guide audio is forced by the upstream preset; the wrapper rejects a missing audio stream in the output if the guide had one.
- Tela binary **v0.5.26**, Linux CUDA 13.4 release pinned by SHA-256; model revisions, exact file lengths and LFS SHA-256 are pinned in app.py. Cached assets are verified in the CPU preparation stage (unchanged, revision-pinned HF files may reuse a metadata-bound SHA receipt; mutable legacy shared checkpoints are rehashed); shared Hugging Face snapshots are reused without copying. Only requested mode weights are prepared.
- First-stage runner requests one RTX PRO 6000 Blackwell, short-lived single-use worker; CPU preparation has no GPU. No claim of GPU performance or edit quality in this integration until actual smoke tests.

## Run

From the repository root, with the project's configured Modal profile and existing model-store Volume v2:

    uv run modal run models/video-003-viggle-remake-tela/app.py::main --guide-path "inputs/guide.mp4" --references "inputs/character_sheet.png" --mode swap --frames 90 --size 0.57mp --seed 104 --guide-megapixels 0.28mp --prompt "Describe the desired swap using <Video 1> and <Picture 1>."

Optional CPU-only weight preparation (no GPU render):

    uv run modal run models/video-003-viggle-remake-tela/app.py::prepare --mode swap
    uv run modal run models/video-003-viggle-remake-tela/app.py::prepare --mode edit

For a painted keyframe or mixed image references, pass references as an ordered JSON string (PowerShell single quotes around the JSON):

    uv run modal run models/video-003-viggle-remake-tela/app.py::main --guide-path "inputs/guide.mp4" --references '["inputs/sheet.png","inputs/frame0.png"]' --mode swap --pins "none,0" --frames 107 --size 1024x576 --seed 42 --prompt "Describe the changed character and retained action."

    uv run modal run models/video-003-viggle-remake-tela/app.py::main --guide-path "inputs/guide.mp4" --references '["inputs/painted_frame12.png","inputs/painted_frame190.png"]' --mode edit --pins "12,190" --frames 226 --size 0.57mp --seed 42 --prompt "Describe the edit in the two painted keyframes and what to retain."

Prompt quality matters: per upstream Ref2VA prompt guidance, specify the subjects, summary, retention, detailed action, soundscape, and music handling instead of a vague one-line instruction. Use only media and identities you are authorized to edit, and don't imply official endorsement.

## Bounded parameters

One source video (MP4/MOV/MKV/WebM); 1–16 ordered images (PNG/JPEG/WebP), combined upload ≤ 512 MiB. Pins are zero-based; use one value per image or none, and omit the flag for all unpinned. Frames are explicit valid H3 frame counts 17k+5, 5–226 (90≈3.75s, 226≈9.42s at 24fps); the wrapper disallows silent rounding. Positive 32-bit seed for reproducibility. Resolution accepts multiples of 32 (256–2048 per side, ≤2 MP) or 0.1–2.0mp; reduced guide conditioning resolution is optional (e.g. 0.28mp). These are conservative wrapper bounds, not upstream model maxima.

Outputs: MP4 plus Tela log and JSON metrics in outputs/viggle-remake-tela (or a new explicit --output-path). The Modal output is retained in model-store under inference/viggle-remake-tela/<run-id>; a durable receipt is written last after frame/audio/container checks, then local readback verifies it against the RPC result and checks MP4/log hashes before publishing them. GPU render duration includes CLI/model initialization; it is not a pure DiT measurement. GPU sampled utilization/memory is reported separately.

## Evidence and conditions

CPU integration: pytest tests/test_tela_viggle.py validates exact CLI construction, mode/asset selection, bounds, reference order, run-key confinement, and cache integrity. No GPU run, weights download, paid resource allocation or deployment performed as part of implementation.

- [Tela v0.5.26 CLI](https://github.com/sfumato-ai/tela/blob/v0.5.26/docs/cli.md)
- [Viggle preset](https://github.com/sfumato-ai/tela/blob/v0.5.26/native/presets/viggle-remake.txt)
- [Viggle/Viggle-Remake pinned revision](https://huggingface.co/Viggle/Viggle-Remake/tree/7e5be143702dd53b9154482de673b8519ed2d4d6)
- [Shared Comfy-Org H3 assets](https://huggingface.co/Comfy-Org/MiniMax-H3/tree/7361244d1a5a44bb6d1b3e72b9b2fe3d7bba968e)
- [Tela v0.5.26 release](https://github.com/sfumato-ai/tela/releases/tag/v0.5.26)

Powered by Viggle Remake / MiniMax H3. The model weights use the MiniMax H3 Community License, while Tela uses its own BUSL-1.1 license. Review their terms, especially commercial or hosted services, attribution and redistribution, before any production offering. This code downloads the weights for local/private use and does not redistribute them.
