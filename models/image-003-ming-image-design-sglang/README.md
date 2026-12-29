# Ming Design 0.2 / SGLang experimental candidate

Same pinned 0.2 Design checkpoint as vLLM-Omni, same verified cache manifest,
one PRO6000, exact BF16 native SGLang 1.0.1 with the proven Layer wheel lock.
Production default is unchanged. SGLang upstream v1.0.1 and current main do
not explicitly register 0.2 Design (0.1 Design and 0.2 Layer are registered).
The author notes that both 0.1 and 0.2 use the same inference code. We verified
all seven architecture JSONs identical and 16,342 tensor names, dtypes and shapes
identical across 16 safetensor header files per model (HTTP Range metadata).
The official external registration extension maps only the exact 0.2 Design
checkpoint to the native Ming pipeline and native Design sampling class.
No weights renamed, converted or substituted; the local symlink is named 0.2.

Upstream:
- https://github.com/inclusionAI/Ming-Image
- https://github.com/sgl-project/sglang/blob/v1.0.1/python/sglang/multimodal_gen/configs/pipeline_configs/ming_image.py
- https://github.com/sgl-project/sglang/blob/v1.0.1/python/sglang/multimodal_gen/runtime/utils/external_model_package.py

The SGLang native sampler preserves official CPU RNG, BF16 plus float32
latent stream, CFG1, 12 steps, 2048x2048, PNG RGBA. The model is a private,
separately deployable optional engine profile in the generic catalog.
Use `uv run python run.py inspect image-003 --profile sglang`; the short
selector without a profile retains vLLM. Deployment is explicitly opt-in via
`uv run python run.py deploy image-003 --profile sglang --dry-run`. Test matched prompt and seed42 from prior Design
acceptance; repeat byte identity within engine is useful, not a cross-engine
requirement. Design-Layer is a different model/operation.

Offline: uv run python -m pytest -q tests/test_ming_design_sglang.py

## Real acceptance (2026-12-29)

Single RTX PRO6000 / same BF16 checkpoint, 2048x2048, 12 steps, CFG1,
matched teacup prompt and seed42. One cold and repeated identical request
on the same engine container; both 2048x2048 RGBA PNGs passed size and
SHA256 readback, repeated output byte-identical. No new weight download,
no snapshot, no VAE tiling, no CPU offload, no torch.compile.

| Metric | SGLang 1.0.1 candidate | vLLM-Omni 0.34 baseline |
| --- | ---: | ---: |
| Engine initialization | 63.03 s | 214.41 s |
| Startup RPC | 71.28 s | 219.05 s |
| First native inference | 39.81 s | 16.15 s |
| Repeated native inference | 21.28 s | 11.44 s |
| First SDK result | 50.312 s | 21.579 s |
| Repeated SDK result | 27.187 s | 15.046 s |
| Sampled peak GPU memory | 68,751 MiB | 89,354 MiB |

Cold-start reduction ~70.6%, but repeated inference slower. This is a
single seed and prompt, not a varied-input throughput benchmark. SGLang
repeated conditioning took 0.0012 s; it should not be conflated with
new-prompt performance. Both images are essentially similar in composition
and cup detail. Both unexpectedly include poster typography despite the
negative wording, and SGLang typography is slightly more distorted. Pixel
RGB mean absolute difference ~6.49/255; 256px luminance block SSIM ~0.907
between engines, not a quality ranking. Each engine's repeat is internally
deterministic, but engines are not bit-equivalent. No corruption; alpha
channel retained. This fixture intentionally produced an opaque scene.

Temporary test app stopped and owned GPU container list empty. The candidate
was not deployed into production. Retain vLLM as the default until the
service owner decides; SGLang is useful when latency to first image is primary.
