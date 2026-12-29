"""CPU-only streaming validation of pinned HF files in the prepared Volume V2."""
import concurrent.futures
import hashlib
import json
from pathlib import Path
import sys
import time

HERE=Path(__file__).resolve().parent
if len(HERE.parents)>1: sys.path.insert(0,str(HERE.parents[1]))
from runtime.config.model_cache import verify_cache

def verify_one(path, expectation):
    count=path.stat().st_size
    if count!=expectation["size"]:
        raise ValueError("Size mismatch: "+str(path))
    hasher=hashlib.sha256()
    git=hashlib.sha1()
    git.update(f"blob {count}\0".encode())
    with path.open("rb") as stream:
        for chunk in iter(lambda:stream.read(8*1024*1024),b""):
            hasher.update(chunk)
            if not expectation["sha256"]: git.update(chunk)
    sha=hasher.hexdigest()
    if expectation["sha256"]:
        if sha!=expectation["sha256"]: raise ValueError("LFS SHA mismatch: "+str(path))
    elif git.hexdigest()!=expectation["git_blob"]:
        raise ValueError("Git blob mismatch: "+str(path))
    return {"bytes":count,"sha256":sha}

def verify_all(spec,lock):
    start=time.perf_counter()
    paths,fingerprint=verify_cache(spec,phase="wangp_weight_audit")
    if set(paths)!=set(lock): raise ValueError("Cache component mismatch")
    jobs=[(k,n,paths[k]/n,e) for k,files in lock.items() for n,e in files.items()]
    results={}
    def one(args):
        k,n,p,e=args
        return k+"/"+n,verify_one(p,e)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        for key,value in pool.map(one,jobs):
            results[key]=value
            print("SHA_VERIFIED",key,value["bytes"],flush=True)
    return {"status":"passed","fingerprint":fingerprint,"files":results,"count":len(results),
            "bytes":sum(x["bytes"] for x in results.values()),"seconds":time.perf_counter()-start}

def main(argv=None):
    import argparse
    import os
    from runtime.utils.outputs import validate_path_component
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile",required=True)
    parser.add_argument("--workspace",required=True)
    parser.add_argument("--environment",default="main")
    parser.add_argument("--run-id",required=True)
    parser.add_argument("--output",required=True,type=Path)
    parser.add_argument("--shape-backend",choices=("pixal3d","vecshape"),default="pixal3d")
    parser.add_argument("--execute",action="store_true")
    args=parser.parse_args(argv)
    validate_path_component(args.run_id)
    if not args.execute:
        print("PLAN: CPU-only hash audit; pass --execute")
        return
    if args.output.exists(): raise FileExistsError(args.output)
    if any(os.getenv(k) for k in ("MODAL_TOKEN_ID","MODAL_TOKEN_SECRET","MODAL_SERVER_URL")):
        parser.error("Remove token/server overrides before selecting profile")
    import modal
    from runtime.serving.modal_setup import model_mounts,runtime_image
    from runtime.utils.files import atomic_json
    os.environ.update(MODAL_PROFILE=args.profile,MODAL_ENVIRONMENT=args.environment)
    suffix=".vecshape" if args.shape_backend=="vecshape" else ""
    spec=json.loads((HERE/f"model{suffix}.candidate.json").read_text())
    lock=json.loads((HERE/f"weight-lock{suffix}.json").read_text())
    if modal.Workspace.from_context().hydrate().name!=args.workspace: raise RuntimeError("Wrong workspace")
    app=modal.App("wangp-3d-weight-audit-"+args.run_id)
    image=runtime_image("debian_slim",python_version="3.12",env={},
       files=[(HERE/"weights_audit.py","/opt/weights_audit.py")])
    fn=app.function(image=image,cpu=4,memory=4096,timeout=900,startup_timeout=300,
       min_containers=0,max_containers=1,buffer_containers=0,retries=0,
       scaledown_window=2,single_use_containers=True,volumes=model_mounts(spec))(verify_all)
    with modal.enable_output(),app.run(environment_name=args.environment):
        print("APP_ID",app.app_id,flush=True)
        receipt=fn.remote(spec,lock)
        receipt["app_id"]=app.app_id
    args.output.parent.mkdir(parents=True,exist_ok=True)
    atomic_json(args.output,receipt)
    print(json.dumps({k:v for k,v in receipt.items() if k!="files"}))
if __name__=="__main__":main()
