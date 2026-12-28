"""CPU-only full SHA256 of the one official pack; can overlap engine image compilation."""
import hashlib
import json
import sys
import time
from pathlib import Path
import modal

root=Path("/opt") if Path("/opt/runtime").is_dir() else Path(__file__).resolve().parents[2]
sys.path.insert(0,str(root))
from runtime.config.model_cache import verify_cache
from runtime.config.model_spec import validate
from runtime.serving.modal_setup import model_mounts
config=Path("/opt/hy41-model.json")
if not config.is_file():config=Path(__file__).with_name("model.json")
spec=validate(json.loads(config.read_text(encoding="utf8")))
sha="42674d2f959a6d58eefc5b0c3e20f8ebad08a1a5c901623c761bf328befe44eb"
size=158758767345
pack="Hy4.1-flash-NVFP4.basalt"
app=modal.App("030-hy41-flash-basalt-cache-check")
image=(modal.Image.debian_slim(python_version="3.12").env({"PYTHONPATH":"/opt"})
       .add_local_dir(str(root/"runtime"),"/opt/runtime",copy=False,ignore=["**/__pycache__/**","**/*.pyc","**/*.pyo"])
       .add_local_file(str(config),"/opt/hy41-model.json",copy=False))
@app.function(image=image,volumes=model_mounts(spec),cpu=4,memory=8192,timeout=1200,startup_timeout=300,
              max_containers=1,min_containers=0,buffer_containers=0,retries=0,single_use_containers=True,scaledown_window=2)
def check():
    paths,fp=verify_cache(spec,phase="cpu_preflight")
    p=paths["model"]/pack
    assert p.stat().st_size==size,p.stat().st_size
    t=time.monotonic();h=hashlib.sha256();n=0
    with p.open("rb") as f:
        while block:=f.read(16*1024*1024):
            h.update(block);n+=len(block)
            if n%(8*1024**3)==0:
                print(f"PACK_HASH_PROGRESS {n}/{size} ({n/size*100:.2f}%)",flush=True)
    assert h.hexdigest()==sha and n==size
    return {"fingerprint":fp,"sha256":sha,"bytes":size,"hash_seconds":round(time.monotonic()-t,3)}
@app.local_entrypoint()
def main(receipt:str):
    call=check.spawn()
    print("APP_ID",app.app_id,"CPU_CALL",call.object_id,flush=True)
    x=call.get()
    print("CACHE_RECEIPT",json.dumps(x),flush=True)
    Path(receipt).write_text(json.dumps(x,indent=2),encoding="utf8")
