# Tela RelayVSR X4 / same-source A/B (2026-12-28)

This is a bounded offline benchmark runner, not a deployed service. It targets the ten source clips produced independently in the existing Modal model-store Volume:
inference/model-results/relayvsr-ab-1228/source/manifest.json.

- Tela release v0.6.1, official cu134 archive SHA-256 f98abb5fc3c8865473b71198e2b5e3337b21c600a2b50ee260498bc363d81b42.
- Original RelayVSR X4 from kopper/RelayVSR revision 751954dc8adf34aa1d636a39fc548b9089703c85, BF16 Wan and FP32 Flash, identical upstream files to the LightX2V comparison.
- The Tela preparation changes only Safetensors keys and singleton shapes. Its complete 834-tensor canonical key/shape schema matches independently pinned Comfy-Org metadata. Original and output tensor payload SHA-256 b28169bd7501f7411a7db1f29c7ed8531fe2b27b8b3674eb2108bb8e72fdaaf8. No quantization or tensor data conversion.
- CPU preflight confirmed the native model family relayvsr and weight format BF16, then validated the native multi-guide CLI path with two synthetic input files. The actual 4K GPU batch is a separate acceptance stage.
- One RTX PRO 6000 function, zero automatic retries, 45 minute function limit. One native resident engine via --guides, sequential source pairing, seed 42; 15-frame keyframe stride. Native 5376x3072 frames use H.264 CRF0 yuv420p ultrafast (lossless relative to the YUV420 representation), followed by common centered 16:9 crop and Lanczos scaling to 3840x2160, H.264 CRF18 fast yuv420p. Sources are never overwritten.
- The adapter checks every source SHA and exact frame count and FPS, then verifies native and final dimensions/timing, full final decode and SHA after Volume staging. Each 4K output is committed before its corresponding temporary native file is cleaned up. A final manifest is committed only after ten validated clips. Native engine log and per-clip timing/VRAM measurements are retained.
- GPU wall, per-clip native sampling/decode time, and CPU overlap/postprocessing timings are separate metrics. The output comparison is same upstream weight and seed, not a promise of identical pixels or equal kernels.
- CPU preparation of the derived checkpoint took 51.538 seconds. The original native BF16 dry run and subsequent batch dry run completed. Two earlier CPU-only registration/image failures were stopped, with no GPU allocation; the fixes were POSIX ENV paths and default ephemeral disk sizing.

Run only after verifying the intended Modal profile and receiving the source manifest:
modal run experiments/relayvsr_ab_tela.py --stage prepare
modal run experiments/relayvsr_ab_tela.py --stage prepare-batch
modal run experiments/relayvsr_ab_tela.py --stage batch

The final command allocates GPU compute and must only be executed once for this approved benchmark batch.
