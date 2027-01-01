"""Experimental local CPU finish for a released TRELLIS.2 xatlas GPU handoff.

No Modal calls, no model weights, no GPU. Explicit finalization is intentionally
separate from GPU inference so CPU Telea/PNG/GLB never extend a GPU lease.
"""
import argparse
import json
from pathlib import Path
import sys
import tempfile
import time
import zipfile

HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent/"3d-001-wangp-pixal3d"),str(HERE.parents[1])]
from export_pair import HOST_FIELDS,Timer,cpu_finish_versions,finish_host_payload
from runtime.utils.files import atomic_json,read_json,sha256_file
from wangp_runner import inspect_glb


def load_payload(path, meta):
    import numpy as np
    if path.stat().st_size!=meta["payload_bytes"] or path.stat().st_size>512*(1<<20):
        raise ValueError("Staged handoff size mismatch")
    if sha256_file(path)!=meta["payload_sha256"]:
        raise ValueError("Staged handoff SHA256 mismatch")
    with zipfile.ZipFile(path) as z:
        members=z.infolist()
        if len(members)!=len(HOST_FIELDS) or {m.filename for m in members}!={n+".npy" for n in HOST_FIELDS} or any(
            m.compress_type!=zipfile.ZIP_STORED or m.file_size!=m.compress_size for m in members
        ) or sum(m.file_size for m in members)>512*(1<<20):
            raise ValueError("Unexpected or compressed CPU handoff members")
    with np.load(path,allow_pickle=False) as z:
        arrays={k:z[k] for k in HOST_FIELDS}
    p,n,u,f=(arrays[k] for k in ("positions","normals","uv","faces"))
    if not (p.ndim==2 and p.shape[1]==3 and len(p)>0 and n.shape==p.shape and u.shape==(len(p),2)
            and f.ndim==2 and f.shape[1]==3 and len(f)>0 and f.dtype.kind in "iu"
            and f.min()>=0 and f.max()<len(p)
            and all(np.isfinite(x).all() for x in (p,n,u)) and u.min()>=0 and u.max()<=1):
        raise ValueError("Invalid geometry or UV arrays")
    mask=arrays["mask"]
    if (mask.dtype!=np.bool_ or mask.shape!=(4096,4096)
        or arrays["color"].shape!=(4096,4096,3) or any(arrays[k].shape!=(4096,4096) for k in ("alpha","metal","rough"))
        or any(arrays[k].dtype!=np.uint8 for k in ("color","alpha","metal","rough"))):
        raise ValueError("Expected genuine raw dual 4K material channels")
    mapped,canonical=arrays["mapped_faces"],arrays["canonical_faces"]
    if mapped.shape!=f.shape or canonical.ndim!=2 or canonical.shape[1]!=3 or not len(canonical):
        raise ValueError("Missing canonical mesh witness")
    return arrays


def finish(receipt_path,payload_path,output,report_path,*,compare_sequential=False):
    rr=read_json(receipt_path); release=read_json(receipt_path.with_suffix(receipt_path.suffix+".release.json"))
    if not (rr.get("status")=="gpu_stage_passed" and rr.get("cpu_finish",{}).get("mode")=="xatlas_deferred_lossless"
            and release.get("app_id")==rr.get("app_id") and release.get("release_verified") is True
            and release.get("state")=="stopped" and release.get("owned_count")==0):
        raise RuntimeError("CPU finalization starts only after a verified stopped GPU App")
    from export_quality import surface_probe
    import numpy as np
    meta=rr["cpu_finish"]
    if cpu_finish_versions()!=meta["versions"]:
        raise RuntimeError("CPU package versions must match the GPU handoff: "+json.dumps(meta["versions"]))
    if output.exists() or report_path.exists():
        raise FileExistsError("Refuse to overwrite finalized artifacts")
    start=time.perf_counter(); stages={}
    payload=load_payload(payload_path,meta)
    report={"status":"running","gpu_app_id":rr["app_id"],"payload":meta["payload_sha256"],"gpu_stages":meta,
            "cpu_stages":stages}
    timer=Timer(report,lambda:None)
    stages["validate_and_load_handoff"]=time.perf_counter()-start
    asset,(idx,uv,maps),coverage=finish_host_payload(payload,timer,stages,parallel=True)
    if compare_sequential:
        baseline={}
        _,(_,_,other),_=finish_host_payload(payload,timer,baseline,parallel=False)
        if not all(np.array_equal(a,b) for a,b in zip(maps,other)):
            raise RuntimeError("Parallel CPU fill changed material pixels")
        report["sequential_cpu_comparison"]={"stages":baseline,"pixel_exact":True}
    output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as td:
        candidate=Path(td)/"asset.glb"
        with timer.stage(stages,"glb_encode_write"):
            asset.export(str(candidate),extension_webp=False)
        with timer.stage(stages,"readback_quality"):
            glb=inspect_glb(candidate,require_native_camera=False,expected_pbr_maps=maps)
            evidence,_=surface_probe(payload["canonical_faces"],payload["mapped_faces"],idx,uv,maps,int(payload["canonical_vertex_count"]))
            if evidence["missing_faces"]!=0 or evidence["matched_fraction"]!=1:
                raise RuntimeError("Deferred xatlas lost canonical triangles")
        candidate.replace(output)
    report.update(status="passed",glb=glb,geometry=evidence,covered_texel_fraction=coverage,
                  pbr_pixels_exact_after_glb_readback=True,cpu_total_seconds=time.perf_counter()-start)
    atomic_json(report_path,report)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("receipt","payload","output","report"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--compare-sequential",action="store_true")
    a=p.parse_args()
    from runtime.serving.mesh_gpu import HostMemorySampler,host_stage
    with HostMemorySampler() as mem:
        host_stage("cpu_handoff_validate")
        result=finish(a.receipt,a.payload,a.output,a.report,compare_sequential=a.compare_sequential)
    result["host_memory"]=mem.report()
    atomic_json(a.report,result)
    print(json.dumps(result))


if __name__=="__main__":
    main()
