"""Deploy with: uv run python -m modal deploy pipeline/deploy_shot.py."""
from pathlib import Path
import json
import os
import modal

from orchestration.execution import run
from orchestration.protocol import APP_NAME, state_path
from runtime.serving.modal_setup import model_volume
from runtime.config.model_directories import canonical_model_module
from runtime.config.storage import VOLUME_MOUNT, VOLUME_SUB_PATH, volume_key, runtime_volume_name
from orchestration import workflow_recovery
from runtime.tasks.task_identity import intent_digest
from runtime.utils.volume_records import read_record

root = Path(__file__).resolve().parents[1]
deployment_version = os.environ.get("MODEL_DEPLOY_VERSION", "manual")
# The cloud app also includes local orchestration files mounted copy=False.
# Keep its deployment fingerprint in the image to prevent a silent skipped
# deployment when source-version metadata changes but Python entrypoints do not.
image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("modal>=1.6.3,<2")
         .env({"PYTHONPATH": "/opt", "MODEL_DEPLOY_VERSION": deployment_version}))
def mount_sources(image):
    image = image.add_local_dir(str(root / "runtime"), "/opt/runtime", copy=False)
    image = image.add_local_dir(str(root / "orchestration"), "/opt/orchestration", copy=False)
    image = image.add_local_dir(str(root / "pipeline"), "/opt/pipeline", copy=False)
    for config in root.glob("models/*/model.json"):
        image = image.add_local_file(str(config), "/opt/" + config.relative_to(root).as_posix(), copy=False)
        validator = json.loads(config.read_text(encoding="utf-8")).get("validator_module")
        if validator:
            source = Path(*canonical_model_module(validator).split(".")).with_suffix(".py")
            image = image.add_local_file(str(root / source), "/opt/" + source.as_posix(), copy=False)
    return image

control_image = mount_sources(image.pip_install("fastapi==0.165.0", "httpx>=0.27,<1"))
image = mount_sources(image)
app = modal.App(APP_NAME)


from runtime.serving.deployment_probe import assert_deployment_version, register_probes, versioned_name

register_probes(app, image, deployment_version)


volume = model_volume()
claims = modal.Dict.from_name(APP_NAME + "-claims", create_if_missing=True)


def run_shot(payload, identity, expected_deployment_version=None):
    assert_deployment_version(expected_deployment_version)
    if payload.get("recovery_schema") == workflow_recovery.SCHEMA:
        manifest = workflow_recovery.load_plan(volume, identity, runtime_volume_name(), intent_digest(payload))
        return workflow_recovery.execute(volume, manifest, modal, run, claim_registry=claims)
    # Check durable state first, then use an atomic distributed claim. Volume file
    # locks alone cannot exclude owners running in different Modal containers.
    try:
        existing = read_record(volume, volume_key("/" + state_path(identity)))
    except FileNotFoundError:
        existing = None
    if existing is not None:
        if existing["payload_hash"] != intent_digest(payload):
            raise ValueError("Cloud workflow configuration changed")
        return existing
    if workflow_recovery._read(volume, workflow_recovery.plan_path(identity)) is not None:
        raise RuntimeError("Durable workflow plan exists; use its recovery protocol")
    if not claims.put(identity, intent_digest(payload), skip_if_exists=True):
        raise RuntimeError("Workflow is already claimed; inspect its state instead of replaying")
    return run(payload, identity)

def resume_shot(identity, payload_hash, expected_deployment_version=None):
    assert_deployment_version(expected_deployment_version)
    manifest = workflow_recovery.load_plan(volume, identity, runtime_volume_name(), payload_hash)
    return workflow_recovery.execute(volume, manifest, modal, run, recover=True, claim_registry=claims)

# Keep the stable endpoint for legacy callers, but new managed workflows use
# their exact version tag. Both refer to the same source-imported function.
_workflow_options = dict(image=image, env={"MODEL_DEPLOY_VERSION": deployment_version,
                                            "MODEL_VOLUME_NAME": runtime_volume_name()},
                         cpu=0.25, memory=512,
                         volumes={VOLUME_MOUNT: volume.with_mount_options(sub_path=VOLUME_SUB_PATH)},
                         timeout=86400, retries=0, max_containers=32)
_workflow_entry = run_shot
run_shot = app.function(name="run_shot", **_workflow_options)(_workflow_entry)
_workflow_tag = versioned_name("run_shot", deployment_version)
if _workflow_tag != "run_shot":
    app.function(name=_workflow_tag, **_workflow_options)(_workflow_entry)
_resume_entry = resume_shot
resume_shot = app.function(name="resume_shot", **_workflow_options)(_resume_entry)
_resume_tag = versioned_name("resume_shot", deployment_version)
if _resume_tag != "resume_shot":
    app.function(name=_resume_tag, **_workflow_options)(_resume_entry)

# Same deployment, separate HTTP and long-running workflow pools.
from pipeline.control_api import register as register_control_api
tasks = register_control_api(app, control_image)
