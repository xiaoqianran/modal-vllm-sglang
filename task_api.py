"""Keep existing media URLs private and expose an OpenAI-compatible language endpoint."""
import modal
from pipeline.control_api import tasks as media_api
from pipeline.deploy_shot import control_image
from pipeline.language_api import attach
from runtime.delivery.r2 import deployment_options

app = modal.App("modal-vllm-sglang-tasks")
options = dict(image=control_image, cpu=0.5, min_containers=0,
               scaledown_window=30, timeout=600)
language_secret = modal.Secret.from_name("qwen4-shared-api-key", required_keys=["LLM_API_KEY"])


media_options = {**options, **deployment_options(app, control_image)}


@app.function(**media_options)
@modal.concurrent(max_inputs=16, target_inputs=12)
@modal.asgi_app(requires_proxy_auth=True)
def tasks():
    return media_api()


@app.function(**options, secrets=[language_secret])
@modal.concurrent(max_inputs=16, target_inputs=12)
@modal.asgi_app()
def language():
    from fastapi import FastAPI
    return attach(FastAPI(docs_url=None, redoc_url=None, openapi_url=None))
