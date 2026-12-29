"""Shared image construction for online and media services."""
import os

from runtime.config.model_cache import cache_directory


def build_image(spec, *, offline):
    from runtime.serving.modal_setup import runtime_image
    root = cache_directory(spec)
    env = {**spec.get("env", {}), "HF_HOME": root,
           "SGLANG_DIFFUSION_CACHE_ROOT": root + "/sglang"}
    if os.environ.get("MODEL_DEPLOY_VERSION"):
        env["MODEL_DEPLOY_VERSION"] = os.environ["MODEL_DEPLOY_VERSION"]
    if spec.get("memory_snapshot", "off") == "gpu":
        env.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "1")
    if offline:
        env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    else:
        env.update(HF_HUB_OFFLINE="0", TRANSFORMERS_OFFLINE="0")
    from runtime.serving.versioned_image import RECEIPT_ENV, read_receipt, receipt_remote
    if path := os.environ.get(RECEIPT_ENV):
        source = receipt_remote(spec, read_receipt(path))
        return runtime_image(source, env=env)
    return runtime_image(spec["image"], env=env, commands=spec.get("build_commands", ()),
                         uv_packages=spec.get("uv_packages", ()),
                         apt_packages=spec.get("apt_packages", ()),
                         python_version=spec.get("python_version"),
                         uv_torch_backend=spec.get("uv_torch_backend"),
                         uv_extra_index_url=spec.get("uv_extra_index_url"),
                         uv_only_binary=spec.get("uv_only_binary", False),
                         uv_requirements=spec.get("uv_requirements"))
