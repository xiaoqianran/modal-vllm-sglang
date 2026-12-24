# DiffSynth-Studio: model-level adapter design

Do not add another scheduler, a generic arbitrary-pipeline API, or a fake
OpenAI endpoint. DiffSynth-Studio is a Python pipeline library, not a
universal HTTP service. Each model has specific input and component contracts.

Primary reference:
[official Ming-Image-0.2-Design example](https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/ming_image/model_inference/Ming-Image-0.2-Design.py) and
[model inference documentation](https://github.com/modelscope/DiffSynth-Studio/blob/main/docs/en/Pipeline_Usage/Model_Inference.md).

The Ming example loads a BF16 CUDA MingImagePipeline.from_pretrained with
transformer, VAE, MLLM, connector, MLP configs and the MLLM tokenizer.
It calls with prompt, height, width, seed, num_inference_steps=12 and
cfg_scale=1.0; image editing additionally uses edit_image (PIL).
Ming is already present as a managed Omni service; do not silently change it.

Proposed next adapter:
1. Separate explicit model directory/spec and app name, pin the DiffSynth
   revision + dependency lock and exact HF revisions/files. Use existing
   shared component cache declarations and verified local model paths
   (ModelConfig(path=...)); never trigger implicit ModelScope/HF downloads
   on the GPU. Tokenizer also comes from the verified local MLLM snapshot.
2. Narrow model-specific SDK client: validate payload, translate size into
   width and height, call the pipeline, return encoded PNG; implement edit
   only after exact edit_image verification. Keep generation and edit
   parameter validation explicit. No dynamic import from user input.
3. Reuse runtime generate_one, durable submission, output receipt, preview
   if applicable, and local/HF delivery. Current native client admission is
   deliberately limited to audio and file-based v2v. Extend it to a serial
   native image class only when a concrete tested pipeline is available;
   Graph/ComfyUI workflow or HTTP transport is not implied.
4. CPU fixture of parameter mapping and actual PNG validation, then explicit
   GPU smoke for both operations and single-flight cache/cleanup. Compare
   output and timing to the current Omni baseline before selecting a default.

This document is a checked integration contract, not an implemented or
GPU-verified DiffSynth service.
