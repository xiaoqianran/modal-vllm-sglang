"""Ming 0.2 Design: bounded, opt-in text-only startup candidate (not a deployment)."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from runtime.config.model_spec import validate
from runtime.config.model_cache import component_specs
from runtime.tasks.task_identity import intent_digest
from runtime.tasks.task_spec import prepare, result_prefix
from runtime.utils.files import atomic_json
from runtime.tasks.job_client import remote_cache_fingerprint
from runtime.tasks.artifacts import read_image
from runtime.serving.versioned_image import RECEIPT_ENV, receipt_local
from tools.prepare_image import build, build_plan

PROMPT = ("Editorial design poster of a small red ceramic teacup with a handle, on an ivory tabletop "
          "near a window. A sunbeam, shadow, and elegant negative space. Crisp photographic material "
          "texture, no typography, no lettering.")
KV_BYTES = 12 * 1024**3
BUDGET_SECONDS = 1120
MANIFEST = ROOT / "models/image-003-ming-image-design/model.json"
# Uses only official vLLM-Omni v0.34.0 typed deploy fields/forwarded engine extras.
# Keep the existing stage1 regional compilation; do not reduce dtype/steps/shape.
CANDIDATE_YAML = "/opt/ming-coldstart.yaml"
CANDIDATE_COMMAND = (
    "python -c \"import pathlib, yaml; from vllm_omni.config.stage_config import load_deploy_config; "
    "from vllm_omni.engine.arg_utils import OmniEngineArgs; from dataclasses import fields; "
    "p=pathlib.Path('/opt/ming-single.yaml'); d=yaml.safe_load(p.read_text()); "
    "assert d['dtype']=='bfloat16' and [s['stage_id'] for s in d['stages']]==[0,1]; "
    "assert d['stages'][0]['max_model_len']==4096 and all(s['devices']=='0' for s in d['stages']); "
    "d['stages'][0]['skip_mm_profiling']=True; "
    f"d['stages'][0]['kv_cache_memory_bytes']={KV_BYTES}; "
    "d['stages'][1]['diffusion_flashinfer_autotune']=False; "
    f"q=pathlib.Path('{CANDIDATE_YAML}'); q.write_text(yaml.safe_dump(d)); parsed=load_deploy_config(q); "
    f"assert parsed.dtype=='bfloat16' and parsed.stages[0].skip_mm_profiling is True and parsed.stages[0].engine_extras['kv_cache_memory_bytes']=={KV_BYTES}; "
    "assert parsed.stages[1].engine_extras['diffusion_flashinfer_autotune'] is False; "
    "assert {'skip_mm_profiling','kv_cache_memory_bytes','diffusion_flashinfer_autotune'} <= {f.name for f in fields(OmniEngineArgs)}; "
    "print('MING_TEXT_ONLY_CANDIDATE_CONFIG_OK')\""
)


def candidate():
    original = validate(json.loads(MANIFEST.read_text(encoding="utf-8")))
    assert original["operation"] == "t2i" and not original["enable_image_edits"]
    spec = validate({**original,
                     "deployment_profile": "vllm-coldstart",
                     "app_name": "candidate-ming-design-coldstart",
                     "endpoint_label": "candidate-ming-design-coldstart",
                     "build_commands": [*original["build_commands"], CANDIDATE_COMMAND],
                     "command": [CANDIDATE_YAML if v == "/opt/ming-single.yaml" else v
                                 for v in original["command"]]})
    assert component_specs(spec) == component_specs(original)
    return spec


def inputs():
    return [dict(id=label, operation="t2i", prompt=PROMPT, seed=42,
                 params={"size": "2048x2048", "num_inference_steps": 12})
            for label in ("first", "warm")]


def quality(blob, baseline):
    from PIL import Image, ImageChops, ImageStat
    with Image.open(io.BytesIO(blob)) as im, Image.open(io.BytesIO(baseline)) as ref:
        im.load()
        ref.load()
        if im.format != "PNG" or im.size != (2048, 2048) or ref.size != im.size:
            raise RuntimeError("Expected aligned 2048x2048 PNG")
        if not any(lo != hi for lo, hi in im.convert("RGB").getextrema()):
            raise RuntimeError("Uniform output")
        rgba, ref_rgba = im.convert("RGBA"), ref.convert("RGBA")
        diff = ImageStat.Stat(ImageChops.difference(rgba, ref_rgba))
        result = dict(format=im.format, size=list(im.size), mode=im.mode,
                      sha256=hashlib.sha256(blob).hexdigest(),
                      baseline_sha256=hashlib.sha256(baseline).hexdigest(),
                      exact_bytes=blob == baseline, exact_pixels=not any(diff.extrema[c][1] for c in range(4)),
                      channel_mean_absolute_error=diff.mean,
                      channel_rms=diff.rms)
        # Standard local-window SSIM where skimage is installed. No resizing.
        # Keep a clearly named global SSIM fallback (not comparable to local SSIM).
        try:
            import numpy as np
            from skimage.metrics import structural_similarity
        except ImportError:
            # Pure Pillow statistics avoid adding NumPy/skimage to this repo.
            # E[(A-B)^2] = Var(A)+Var(B)+(E[A]-E[B])^2 - 2 Cov(A,B).
            sa, sb = ImageStat.Stat(rgba), ImageStat.Stat(ref_rgba)
            c1, c2 = (0.01*255)**2, (0.03*255)**2
            scores = []
            for channel in range(3):
                am, bm = sa.mean[channel], sb.mean[channel]
                av, bv = sa.var[channel], sb.var[channel]
                cov = (av+bv+(am-bm)**2-diff.rms[channel]**2)/2
                scores.append((2*am*bm+c1)*(2*cov+c2) /
                              ((am*am+bm*bm+c1)*(av+bv+c2)))
            result["global_ssim_rgb"] = sum(scores)/3
        else:
            a = np.asarray(rgba.convert("RGB"), dtype=np.float64)
            b = np.asarray(ref_rgba.convert("RGB"), dtype=np.float64)
            result["local_ssim_rgb"] = float(structural_similarity(a, b, data_range=255, channel_axis=-1))
    return result


def benchmark(spec, receipt_path, baseline_path, output):
    import modal
    from runtime.serving.model_runtime import create_app
    receipt = json.loads(receipt_path.read_text(encoding="utf8"))
    receipt_local(spec, receipt)
    os.environ[RECEIPT_ENV] = str(receipt_path.resolve())
    version = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    if subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT).strip():
        raise RuntimeError("Benchmark requires committed, immutable source")
    os.environ["MODEL_DEPLOY_VERSION"] = version
    baseline = baseline_path.read_bytes()
    baseline_sha = hashlib.sha256(baseline).hexdigest()
    if baseline_sha != "b8a29db3b41fe5a2ef4ce8463eddba9801e1f27d7ccd282a0efcb7205ee5ffab":
        raise ValueError("Baseline artifact is not the verified 2K/seed42 image")
    run_id = "accept-ming-coldstart-" + uuid4().hex[:10]
    spec = validate({**spec, "app_name": run_id, "endpoint_label": run_id,
                     "timeout": 1080, "startup_timeout": 1080, "min_containers": 0,
                     "max_containers": 1, "max_inputs": 1, "target_inputs": 1,
                     "buffer_containers": 0, "scaledown_window": 30, "telemetry_interval": 2})
    volume = modal.Volume.from_name("model-store", version=2)
    fingerprint = remote_cache_fingerprint(spec, volume)
    spec_hash = intent_digest(spec)
    cases = inputs()
    for item in cases: prepare(spec, item)
    output.mkdir(parents=True, exist_ok=False)
    path = output / "spec.json"
    atomic_json(path, spec)
    report = dict(status="prepared", source_commit=version, image_receipt=receipt,
                  cache_fingerprint=fingerprint, spec_hash=spec_hash, app=run_id,
                  baseline_sha256=baseline_sha, inputs=cases, results=[])
    def save(): atomic_json(output / "report.json", report)
    def log(event, **kwargs): print(json.dumps({"event": event, **kwargs}, default=str), flush=True)
    def measure(call):
        remaining = deadline-time.monotonic()
        if remaining <= 0: raise TimeoutError("GPU deadline exhausted")
        future = call()
        log("call_started", id=future.object_id)
        try:
            return future.get(timeout=max(0, deadline-time.monotonic()))
        except BaseException:
            try: future.cancel(terminate_containers=True)
            except Exception: pass
            raise
    app, cls = create_app(path)
    save()
    try:
        with modal.enable_output(), app.run(environment_name="main"):
            report["app_id"] = app.app_id
            save(); log("gpu_app", app_id=app.app_id)
            deadline=time.monotonic()+BUDGET_SECONDS
            model=cls()
            t=time.monotonic()
            info=measure(model.deployment_info.spawn)
            report.update(initial=info, startup_rpc_seconds=time.monotonic()-t)
            save()
            if info["spec_hash"] != spec_hash or info["cache_fingerprint"] != fingerprint:
                raise RuntimeError("Runtime identity mismatch")
            assert "PRO 6000" in str(info["engine_gpu_name"]).upper()
            assert info["container_id"]
            for item in cases:
                prefix=result_prefix(spec,run_id,"001",item["operation"])
                t=time.monotonic()
                record=measure(lambda: model.generate_one.spawn(item,prefix,fingerprint,spec_hash))
                if record.get("status") != "completed": raise RuntimeError("Missing durable receipt")
                artifact=dict(path=prefix+"/"+record["file"], size=record["bytes"], sha256=record["sha256"])
                result=dict(id=item["id"], sdk_seconds=time.monotonic()-t, record=record, artifact=artifact)
                report["results"].append(result);save()
                log("generation_complete", id=item["id"], sdk_seconds=result["sdk_seconds"],artifact=artifact)
            final=measure(model.deployment_info.spawn)
            if final["container_id"] != info["container_id"]: raise RuntimeError("GPU container changed")
            report["final"]=final
        report["status"]="gpu_complete"
    except BaseException as exc:
        report.update(status="failed",error=str(exc),traceback=traceback.format_exc())
    finally:
        save()
        if report.get("app_id"):
            appid=report["app_id"]
            for name,args in (("stop",["app","stop","-y",appid]),
                              ("app-info",["app","info",appid,"--json"]),
                              ("owned",["container","list","--app-id",appid,"--json"]),
                              ("account",["container","list","--json"])):
                proc=subprocess.run([sys.executable,"-m","modal",*args],capture_output=True,
                                    text=True,encoding="utf8",errors="replace",timeout=30)
                (output/(name+".txt")).write_text(proc.stdout+"\n"+proc.stderr,encoding="utf8")
                if name=="app-info" and proc.returncode==0: report["app_state"]=json.loads(proc.stdout)["lifecycle"]["state"]
                if name=="owned" and proc.returncode==0: report["owned_containers"]=json.loads(proc.stdout)
            # Modal may return a transitional "stopping..." state even after
            # app.run exits and app stop succeeds. Bounded reads only, no GPU retries.
            for attempt in range(6):
                if report.get("app_state") == "stopped" and report.get("owned_containers") == []:
                    break
                time.sleep(5)
                for name, args in (("app-info", ["app","info",appid,"--json"]),
                                   ("owned", ["container","list","--app-id",appid,"--json"])):
                    proc = subprocess.run([sys.executable,"-m","modal",*args], capture_output=True,
                                          text=True,encoding="utf8",errors="replace",timeout=30)
                    (output/f"{name}-release-{attempt+1}.txt").write_text(proc.stdout+"\n"+proc.stderr,encoding="utf8")
                    if proc.returncode==0:
                        if name=="app-info": report["app_state"]=json.loads(proc.stdout)["lifecycle"]["state"]
                        else: report["owned_containers"]=json.loads(proc.stdout)
            report["release_verified"]=report.get("app_state")=="stopped" and report.get("owned_containers")==[]
            save()
        for row in report["results"]:
            blob=read_image(row["artifact"],volume)
            (output/(row["id"]+".png")).write_bytes(blob)
            row["quality"]=quality(blob,baseline);save()
        if report["status"]=="gpu_complete" and report.get("release_verified") and len(report["results"])==2:
            report["status"]="completed";save()
        log("gpu_report",status=report["status"],release_verified=report.get("release_verified"))
    return report


def main():
    arg=argparse.ArgumentParser(description=__doc__)
    mode=arg.add_mutually_exclusive_group()
    mode.add_argument("--build",action="store_true",help="CPU only, build and publish a private named image")
    mode.add_argument("--execute",action="store_true",help="One paid ephemeral GPU validation, no retry")
    arg.add_argument("--receipt",type=Path)
    arg.add_argument("--output",type=Path)
    arg.add_argument("--baseline",type=Path)
    args=arg.parse_args()
    spec=candidate()
    request=build_plan(spec,profile="zhangchenzer",environment="main")
    print(json.dumps({"plan":request,"candidate":spec["deployment_profile"],
                      "prompt":PROMPT,"seed":42,"size":"2048x2048","steps":12,
                      "gpu_budget_seconds":BUDGET_SECONDS,
                      "execute":args.execute,"build":args.build}),flush=True)
    if args.build:
        if args.receipt is None: arg.error("--receipt required")
        print(json.dumps(build(spec,request,args.receipt),indent=2),flush=True)
    elif args.execute:
        if not args.receipt or not args.output or not args.baseline:
            arg.error("--receipt, --baseline, --output required")
        if os.environ.get("MODAL_PROFILE")!="zhangchenzer" or os.environ.get("MODAL_ENVIRONMENT")!="main":
            arg.error("Explicit Modal profile zhangchenzer/main required")
        report=benchmark(spec,args.receipt,args.baseline,args.output)
        if report["status"]!="completed": sys.exit(1)


if __name__=="__main__":
    main()

