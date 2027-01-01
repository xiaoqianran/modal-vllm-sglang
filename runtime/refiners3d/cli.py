"""Explicit opt-in, single-call acceptance. Running --phase plan is always offline."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import uuid
from runtime.serving.mesh_gpu import PRO,GPUS,WAN_WHEELS,gpu_profile,require_profile,host_memory,host_memory_record

from .common import (GPU_LIMIT, MAX_IMAGE, MAX_MESH, MODELS, checked_gate, fingerprint,
                     plan, read_input, sha)


def released(app_id, profile, env):
    import time
    from subprocess import run
    base = [sys.executable, "-m", "modal"]
    opts = ["--profile", profile, "--env", env]
    def empty():
        proc = run(base + ["container", "list", "--app-id", app_id, "--json"] + opts,
                   timeout=20, text=True, capture_output=True, check=True)
        apps = run(base + ["app", "list", "--json"] + opts,
                   timeout=20, text=True, capture_output=True, check=True)
        app = next((a for a in json.loads(apps.stdout) if a["app_id"] == app_id), {})
        print(f"CLEANUP {app_id} state={app.get('state')} containers={len(json.loads(proc.stdout))}", flush=True)
        return json.loads(proc.stdout) == [] and app.get("state") == "stopped"
    if empty():
        return True
    run(base + ["app", "stop", app_id, "--yes"] + opts, timeout=40, check=True)
    for _ in range(6):
        if empty():
            return True
        time.sleep(2)
    raise RuntimeError("Stop requested but containers not verified empty for " + app_id)


def require_transfer_client():
    """Refuse a paid run before App creation if local verified readback cannot work."""
    try:
        from modal_benchmark.transfer import download_volume_file, RelayPolicy
    except ImportError as exc:
        raise RuntimeError("Local artifact transfer requires modal-benchmark; install repository dependencies before GPU execution") from exc
    if not callable(download_volume_file) or not callable(RelayPolicy):
        raise RuntimeError("Incompatible modal-benchmark transfer interface")


def remote_receipt_path(output):
    return output.with_suffix(output.suffix + ".remote.json")


def collect_artifacts(volume, output, receipt):
    """Persist durable server success before local transfer, including any failed transfer."""
    from runtime.utils.files import atomic_json, download_volume_file
    if set(receipt["artifacts"]) != {"mesh.glb", "mesh.ply"}:
        raise ValueError("Missing geometry artifacts")
    recovery = remote_receipt_path(output)
    if recovery.exists():
        raise FileExistsError(recovery)
    remote = {**receipt, "delivery_status": "pending"}
    atomic_json(recovery, remote)
    for name, meta in receipt["artifacts"].items():
        rid = receipt["run_id"]
        download_volume_file(volume, f"/inference/model-results/mesh-refiners/{rid}/{name}", output.parent/(rid+"-"+name),
                             expected_sha256=meta["sha256"], max_bytes=512 << 20, refuse_existing=True)
    remote["delivery_status"] = "verified"
    atomic_json(recovery, remote)


def execute(a, png, mesh, ext, expected):
    if any(os.getenv(k) for k in ("MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET", "MODAL_SERVER_URL", "MODEL_VOLUME_NAME")):
        raise ValueError("Unset Modal token/server/volume overrides; use the named profile")
    os.environ.update(MODAL_PROFILE=a.profile, MODAL_ENVIRONMENT=a.environment)
    if a.phase == "gpu":
        require_transfer_client()
    import modal
    from .images import image_for
    from .worker import preflight, run
    if modal.Workspace.from_context().hydrate().name != a.workspace:
        raise RuntimeError("Wrong Modal workspace; no app started")
    is_gpu = a.phase == "gpu"
    rid = a.model + "-" + uuid.uuid4().hex[:12]
    app = modal.App("mesh-refine-" + rid)
    vol = modal.Volume.from_name("model-store", version=2, create_if_missing=not is_gpu and not a.cached_only)
    opt = {"region": "us"} if a.model == "ultrashape" else {}
    # No queue, no background deployment. Each invocation gets its own short-lived App.
    image = image_for(a.model,a.gpu)
    fn = app.function(image=image, volumes={"/data": vol}, cpu=4 if is_gpu else 2,
                      memory=host_memory(a.gpu,a.ram_gib,cap=96) if is_gpu else (4096, 16384),
                      gpu=a.gpu if is_gpu else None, min_containers=0, max_containers=1,
                      buffer_containers=0, retries=0, single_use_containers=True, scaledown_window=2,
                      timeout=GPU_LIMIT if is_gpu else 1800, startup_timeout=240, **opt)(run if is_gpu else preflight)
    app_id = None
    try:
        with modal.enable_output(), app.run(environment_name=a.environment):
            app_id = app.app_id
            print("APP_ID", app_id, flush=True)
            image_id = image.object_id
            if is_gpu and image_id != json.loads(a.gate.read_text(encoding="utf8")).get("image_id"):
                raise ValueError("CPU and GPU image IDs differ; rerun CPU gate")
            args = (a.model, png, mesh, ext)
            call = fn.spawn(*args, a.seed, rid, a.gpu) if is_gpu else fn.spawn(*args, a.cached_only, a.gpu)
            print("CALL_ID", call.object_id, flush=True)
            try:
                result = call.get(timeout=(GPU_LIMIT if is_gpu else 1800) + 270)
            except BaseException:
                call.cancel(terminate_containers=True)
                raise
            if result.get("passed") is not True or result.get("phase") != a.phase:
                raise RuntimeError("Worker did not return a passed result")
            if not is_gpu and result.get("fingerprint") != expected["fingerprint"]:
                raise RuntimeError("Built container code does not match the client")
    except BaseException:
        if app_id:
            # Only stop this new App, including failures after spawn()/get()/cancel().
            stop = subprocess.run([sys.executable, "-m", "modal", "app", "stop", app_id, "--yes", "--profile", a.profile, "--env", a.environment],
                                  check=False, timeout=40)
            print("STOP_REQUEST", app_id, "exit", stop.returncode, file=sys.stderr, flush=True)
            if not released(app_id, a.profile, a.environment):
                raise RuntimeError("App cleanup unverified: " + app_id)
        raise
    verified = released(app_id, a.profile, a.environment)
    receipt = {**result, **expected, "run_id": rid, "app_id": app_id, "call_id": call.object_id,
               "image_id": image_id, "release_verified": verified,"host_memory_request":host_memory_record(a.gpu,a.ram_gib,cap=96),
               "release_check": "modal container list --env "+a.environment+" --json; filter by this app_id"}
    if is_gpu:
        collect_artifacts(vol, a.out, receipt)
        receipt["delivery_status"] = "verified"
    return receipt


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=MODELS)
    p.add_argument("--phase", choices=["plan", "cpu", "gpu"], default="plan")
    p.add_argument("--gpu",choices=GPUS,default=PRO,help="L40S is an explicit unvalidated Ada candidate")
    p.add_argument("--ram-gib",type=int,choices=(16,32),help="Soft host RAM request; retain 96 GiB hard cap")
    p.add_argument("--cached-only", action="store_true", help="CPU gate only: validate pinned local weights without fetching any missing file")
    p.add_argument("--execute", action="store_true", help="Allow bounded paid phase")
    p.add_argument("--private-research-license-reviewed", action="store_true")
    p.add_argument("--profile")
    p.add_argument("--workspace")
    p.add_argument("--environment", default="main")
    p.add_argument("--image", type=Path)
    p.add_argument("--mesh", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--gate", type=Path)
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args(argv)
    if a.cached_only and a.phase != "cpu":
        p.error("--cached-only is a CPU gate option")
    if (a.image is None) != (a.mesh is None):
        p.error("Supply both a coarse mesh and corresponding RGBA image")
    if a.phase != "plan" and not (a.execute and a.private_research_license_reviewed and a.profile and a.workspace and a.out and a.image):
        p.error("Paid phase requires matching profile/workspace, both inputs, --out, --execute and license review")
    expected = {"model": a.model, "fingerprint": fingerprint(a.model,a.gpu),"gpu_profile":gpu_profile(a.gpu), "workspace": a.workspace, "environment": a.environment}
    if a.image:
        if a.image.stat().st_size > MAX_IMAGE or a.mesh.stat().st_size > MAX_MESH:
            p.error("Inputs exceed limits")
        png, mesh, ext = a.image.read_bytes(), a.mesh.read_bytes(), a.mesh.suffix[1:].lower()
        try:
            read_input(png, mesh, ext)
        except ImportError as exc:
            p.error("Local geometry validation needs NumPy, SciPy, trimesh and Pillow; see runtime/refiners3d/README.md: "+str(exc))
        expected.update(image_sha256=sha(png), mesh_sha256=sha(mesh))
    if a.phase == "plan":
        print(json.dumps({**plan(a.model,a.gpu), **expected, "host_memory_request":host_memory_record(a.gpu,a.ram_gib,cap=96),"paid": False}))
        return
    if a.out.exists() or (a.phase == "gpu" and remote_receipt_path(a.out).exists()):
        p.error("Output receipt already exists; recover the existing result instead of repeating GPU")
    if a.phase == "gpu":
        if not a.gate:
            p.error("GPU requires a successful CPU receipt for this exact account, code, model and both inputs")
        gate = json.loads(a.gate.read_text(encoding="utf8"))
        checked_gate(gate, expected)
        if not gate.get("release_verified") or (a.model == "hi3d" and not (gate.get("attention_probe") or {}).get("passed")):
            p.error("CPU gate must include released App and passed native Hi3D attention probe")
    result = execute(a, png, mesh, ext, expected)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("x", encoding="utf8") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
