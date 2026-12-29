"""Dedicated SGLang 1.0.1 registration for checkpoint-compatible Ming Design 0.2."""
from importlib.metadata import version

from sglang.multimodal_gen.configs.pipeline_configs.ming_image import MingImagePipelineConfig
from sglang.multimodal_gen.configs.sample.ming_image import MingImageSamplingParams
from sglang.multimodal_gen.registry import register_pipeline
from sglang.multimodal_gen.runtime.pipelines.ming_image_pipeline import MingImagePipeline

MODEL_ID = "inclusionAI/Ming-Image-0.2-Design"
if version("sglang") != "1.0.1":
    raise RuntimeError("Revalidate the Ming Design 0.2 adapter with this SGLang release")
# Official external-model extension, loaded in this dedicated server only.
# The official author uses the same inference code for both releases.
# All seven configuration documents and all 16,342 tensor names/dtypes/shapes
# were checked against Design 0.1 before introducing this registration.
register_pipeline(
    MingImagePipeline,
    sampling_param_cls=MingImageSamplingParams,
    pipeline_config_cls=MingImagePipelineConfig,
    hf_model_paths=[MODEL_ID],
    overwrite=True,
)
