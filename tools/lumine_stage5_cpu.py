"""Short-lived CPU-only Function queue + exact SASH candidate preflight."""
from pathlib import Path
import concurrent.futures
import hashlib
import json
import os
import sys
import time

import modal

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from runtime.config.model_spec import validate
from runtime.config.storage import VOLUME_MOUNT, VOLUME_SUB_PATH, runtime_volume_name
from runtime.serving.image_builder import build_image
from runtime.serving.lumine_stage5_cpu import prep, batch_task

if modal.is_local():
    name = os.environ["LUMINE_STAGE5_CPU_APP"]
    if not name.startswith("lumine-stage5-cpu-"):
        raise ValueError("Require unique CPU app")
    config = ROOT / "models/language-005-lumine2-sash-wheels/model.json"
    spec = validate(json.loads(config.read_text(encoding="utf-8")))
    app = modal.App(name)
    image = build_image(spec,offline=True).add_local_file(str(config),"/opt/model.json",copy=False)
    volume = modal.Volume.from_name(runtime_volume_name(),create_if_missing=False)
    prepare = app.function(image=image, cpu=2, memory=4096, min_containers=0,
                           max_containers=1, scaledown_window=5, timeout=120,
                           startup_timeout=180, retries=0, serialized=False,
                           volumes={VOLUME_MOUNT: volume.with_mount_options(read_only=True,sub_path=VOLUME_SUB_PATH)})(prep)
    tiny = (modal.Image.debian_slim(python_version="3.12")
            .add_local_python_source("runtime"))
    task = app.function(image=tiny, cpu=0.125, memory=128, min_containers=0,
                        max_containers=3, scaledown_window=5, timeout=20,
                        startup_timeout=60, retries=0, serialized=False)(batch_task)
    @app.local_entrypoint()
    def main(output: str, prep_only: bool = False):
        report={"app_id":app.app_id,"queue":[]}
        if not prep_only:
            start=time.monotonic()
            calls=[task.spawn(i,d) for i,d in ((0,0.8),(1,0.1),(2,0.4))]
            def wait(pair):
                i,call=pair
                result=call.get(timeout=45)
                assert result["index"]==i and result["sha256"]==hashlib.sha256(str(i).encode()).hexdigest()
                # A real FunctionCall log read confirms the per-task receipt.
                completed = time.monotonic()-start
                receipt = False
                for _ in range(5):
                    try:
                        joined = ''.join(e.message for e in call.logs.tail(entries=20))
                        receipt = 'batch_done' in joined and result['sha256'] in joined
                    except Exception:
                        receipt = False
                    if receipt:
                        break
                    time.sleep(1)
                return {"index":i,"call_id":call.object_id,"elapsed_s":completed,
                        "sha256":result["sha256"],"receipt_log":receipt}
            with concurrent.futures.ThreadPoolExecutor(3) as pool:
                for f in concurrent.futures.as_completed([pool.submit(wait,p) for p in enumerate(calls)]):
                    report["queue"].append(f.result())
            report["queue_ok"]=len(report["queue"])==3
            Path(output).write_text(json.dumps(report,indent=2),encoding="utf-8")
        report["prep"]=json.loads(prepare.remote())
        report["ok"]=True
        Path(output).write_text(json.dumps(report,indent=2),encoding="utf-8")
        print(json.dumps(report),flush=True)
