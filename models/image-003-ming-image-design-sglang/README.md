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
separately deployable candidate and not added to the default generic catalog
until actual acceptance. Test matched prompt and seed42 from prior Design
acceptance; repeat byte identity within engine is useful, not a cross-engine
requirement. Design-Layer is a different model/operation.

Offline: uv run python -m pytest -q tests/test_ming_design_sglang.py
