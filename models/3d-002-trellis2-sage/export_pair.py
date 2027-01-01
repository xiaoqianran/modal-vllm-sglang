"""TRELLIS.2 export-UV experiment. Default upstream export is unmodified.

Geometry/raster/baking formulas adapted from Microsoft TRELLIS.2 (MIT; see
EXPORT-NOTICE.txt), matching the *installed* O-Voxel wheel's 500k BVH batching.
Only the UV provider differs between arms. No topology or sampling shortcut.
"""
import hashlib
from importlib.metadata import distribution
import json
from pathlib import Path
import time
from contextlib import contextmanager

WHEEL_SOURCE_SHA = "86b95e7abf995ab7a76afa3c4b2eea0ace2b3bb0693173b603905dafb993acfb"
ARMS = ("xatlas","sprint3d")


def verify_export_source():
    path = distribution("o-voxel").locate_file("o_voxel/postprocess.py")
    if hashlib.sha256(Path(path).read_bytes()).hexdigest() != WHEEL_SOURCE_SHA:
        raise RuntimeError("O-Voxel wheel source differs from audited exporter")
    return WHEEL_SOURCE_SHA


class Timer:
    def __init__(self, receipt, sync):
        self.receipt = receipt
        self.sync = sync
    @contextmanager
    def stage(self, table, name):
        from runtime.serving.mesh_gpu import host_stage
        host_stage("export_"+name)
        self.receipt["active_export_stage"] = name
        self.sync()
        t = time.perf_counter()
        yield
        self.sync()
        table[name] = time.perf_counter()-t
        print("EXPORT_STAGE", name, round(table[name],4), flush=True)
        self.receipt.pop("active_export_stage",None)


def prepare(mesh, s, timer, stages):
    import torch
    import cumesh
    with timer.stage(stages,"pre_simplify"):
        mesh.simplify(16777216)
    # Derive grid as upstream does, from original model voxel size, not 4K atlas size.
    vertices, faces = mesh.vertices.cuda(), mesh.faces.cuda()
    aabb = torch.tensor([[-.5]*3,[.5]*3],device=vertices.device,dtype=torch.float32)
    voxel = torch.as_tensor(mesh.voxel_size,device=vertices.device,dtype=torch.float32).expand(3)
    grid = ((aabb[1]-aabb[0])/voxel).round().int()
    cm = cumesh.CuMesh()
    with timer.stage(stages,"fill_holes"):
        cm.init(vertices,faces); cm.fill_holes(max_hole_perimeter=3e-2)
        vertices,faces = cm.read()
    with timer.stage(stages,"build_original_bvh"):
        bvh = cumesh.cuBVH(vertices,faces)
    with timer.stage(stages,"dual_contouring_remesh"):
        res = grid.max().item()
        cm.init(*cumesh.remeshing.remesh_narrow_band_dc(vertices,faces,center=aabb.mean(0),
            scale=(res+3)/res*(aabb[1]-aabb[0]).max().item(),resolution=res,band=1,
            project_back=.9,verbose=False,bvh=bvh))
    with timer.stage(stages,"decimate_to_face_budget"):
        cm.simplify(s["faces"],verbose=False)
    # CuMesh.uv_unwrap internally removes degenerates. Use that same cleanup
    # before taking the immutable canonical snapshot for *both* providers.
    with timer.stage(stages,"canonical_geometry_and_normals"):
        cm.remove_degenerate_faces()
        cm.compute_vertex_normals()
        positions,triangles = (t.clone() for t in cm.read())
        normals = cm.read_vertex_normals().clone()
    return cm,positions,triangles,normals,(vertices,faces,bvh,aabb,voxel,grid)


def unwrap(backend,cm,positions,triangles,size):
    import numpy as np
    import torch
    if backend == "xatlas":
        v, f, uv, vm = cm.uv_unwrap(compute_charts_kwargs={
            "threshold_cone_half_angle_rad":np.radians(90.0),"refine_iterations":0,
            "global_iterations":1,"smooth_strength":1},return_vmaps=True,verbose=False)
        stat = {"backend":"cumesh_xatlas"}
    elif backend == "sprint3d":
        from uv_atlas import atlas_mesh
        vm,f,uv,stat = atlas_mesh(positions,triangles,size,device="cuda")
        v = positions[vm.long()]
    else:
        raise ValueError("Unknown export arm")
    v,f,uv,vm = v.cuda().contiguous(),f.cuda().int().contiguous(),uv.cuda().contiguous(),vm.cuda().long()
    if not torch.equal(v,positions[vm]) or not torch.isfinite(uv).all() or uv.min()<0 or uv.max()>1:
        raise RuntimeError("UV provider changed positions or returned invalid UV")
    return v,f,uv,vm,stat


def fill_material_maps(color, alpha, rough, metal, inv, *, parallel=True):
    """Independent Telea solves share a read-only mask. Preserve channel order and radii."""
    from concurrent.futures import ThreadPoolExecutor

    import cv2
    import numpy as np

    if not parallel:
        rgb, a, r, m = (cv2.inpaint(c, inv, radius, cv2.INPAINT_TELEA)
                        for c, radius in ((color, 3), (alpha, 1), (rough, 1), (metal, 1)))
    else:
        with ThreadPoolExecutor(max_workers=4, thread_name_prefix="trellis-fill") as pool:
            futures = [
                pool.submit(cv2.inpaint, channel, inv, radius, cv2.INPAINT_TELEA)
                for channel, radius in ((color, 3), (alpha, 1), (rough, 1), (metal, 1))
            ]
            rgb, a, r, m = (future.result() for future in futures)
    rgba = np.concatenate((rgb, a[..., None]), axis=-1)
    return rgba, np.stack((np.zeros_like(inv), r, m), axis=-1)


def bake(mesh, prepared, surface, s, timer, st, *, parallel=False,defer_host=False):
    import torch
    import numpy as np
    from PIL import Image
    import trimesh
    import nvdiffrast.torch as dr
    from o_voxel.postprocess import _batched_unsigned_distance
    from flex_gemm.ops.grid_sample import grid_sample_3d
    vertices,faces,bvh,aabb,voxel,grid = prepared
    v,ft,uv,n = surface
    size = s["texture_size"]
    with timer.stage(st,"raster_4k"):
        ctx = dr.RasterizeCudaContext()
        uv4 = torch.cat([uv*2-1,torch.zeros_like(uv[:,:1]),torch.ones_like(uv[:,:1])],dim=-1)[None]
        rast = torch.zeros((1,size,size,4),device="cuda",dtype=torch.float32)
        for i in range(0,len(ft),100000):
            chunk,_ = dr.rasterize(ctx,uv4,ft[i:i+100000],resolution=[size,size])
            covered = chunk[...,3:4]>0
            chunk[...,3:4] += i
            rast = torch.where(covered,chunk,rast)
        mask = rast[0,...,3]>0
        points = dr.interpolate(v[None],rast,ft)[0][0][mask]
        del ctx,uv4,rast,chunk,covered
    with timer.stage(st,"project_bvh"):
        _,fid,bary = _batched_unsigned_distance(bvh,points,return_uvw=True)
        points = (vertices[faces[fid.long()]]*bary.unsqueeze(-1)).sum(1)
    with timer.stage(st,"trilinear_pbr"):
        attrs = torch.zeros(size,size,mesh.attrs.shape[1],device="cuda")
        attrs[mask] = grid_sample_3d(mesh.attrs,torch.cat([torch.zeros_like(mesh.coords[:,:1]),mesh.coords],-1),
            shape=torch.Size([1,mesh.attrs.shape[1],*grid.tolist()]),
            grid=((points-aabb[0])/voxel).reshape(1,-1,3),mode="trilinear")
    with timer.stage(st,"device_to_host_channels"):
        mask = mask.cpu().numpy()
        def channel(key):
            return np.clip(attrs[...,mesh.layout[key]].cpu().numpy()*255,0,255).astype(np.uint8)
        color,metal,rough,alpha = (channel(k) for k in ("base_color","metallic","roughness","alpha"))
        del attrs
    with timer.stage(st,"device_to_host_mesh"):
        p,norm,tuv,idx = [x.cpu().numpy() for x in (v,n,uv,ft)]
    payload=dict(positions=p,normals=norm,uv=tuv,faces=idx,color=color,alpha=alpha,
                 rough=rough,metal=metal,mask=mask)
    if defer_host:
        return payload
    return finish_host_payload(payload,timer,st,parallel=parallel)


def finish_host_payload(payload,timer,st,*,parallel=True):
    """Exact same CPU operations for the integrated and deferred xatlas paths."""
    import numpy as np
    from PIL import Image
    import trimesh
    color,alpha,rough,metal,mask=(payload[k] for k in ("color","alpha","rough","metal","mask"))
    with timer.stage(st,"telea_inpaint"):
        inv = (~mask).astype(np.uint8)
        rgba, mr = fill_material_maps(color, alpha, rough, metal, inv, parallel=parallel)
    with timer.stage(st,"material_and_host_mesh"):
        mat = trimesh.visual.material.PBRMaterial(
            baseColorTexture=Image.fromarray(rgba),baseColorFactor=np.array([255]*4,dtype=np.uint8),
            metallicRoughnessTexture=Image.fromarray(mr),metallicFactor=1.,roughnessFactor=1.,
            alphaMode="OPAQUE",doubleSided=False)
        p,norm,tuv,idx = (payload[k] for k in ("positions","normals","uv","faces"))
        # Independent copies ensure a second CPU replay does not alter the payload.
        p=p.copy();norm=norm.copy()
        p[:,1],p[:,2] = p[:,2],-p[:,1]
        norm[:,1],norm[:,2] = norm[:,2],-norm[:,1]
        flipped = tuv.copy(); flipped[:,1] = 1-tuv[:,1]
        asset = trimesh.Trimesh(vertices=p,faces=idx,vertex_normals=norm,process=False,
                    visual=trimesh.visual.TextureVisuals(uv=flipped,material=mat))
    return asset,(idx,tuv,(rgba,mr)),float(mask.mean())


HOST_FIELDS=("positions","normals","uv","faces","color","alpha","rough","metal","mask",
             "canonical_faces","mapped_faces","canonical_vertex_count")


def cpu_finish_versions():
    from importlib.metadata import version
    return {name:version(name) for name in ("numpy","opencv-python-headless","pillow","trimesh")}


def stage_cpu_finish(mesh,out,settings,receipt,persist):
    """Experimental xatlas only: stage raw checked geometry and PBR channels, do not inpaint."""
    import numpy as np
    import torch
    from wangp_runner import digest_file
    if not settings["remesh"] or settings["texture_size"]!=4096 or settings["faces"]!=2000000:
        raise ValueError("Not the approved quality configuration")
    verify_export_source()
    r=receipt["cpu_finish"]={"shared":{},"gpu_stages":{},"mode":"xatlas_deferred_lossless",
                             "versions":cpu_finish_versions(),"payload":"cpu-finish.npz"}
    timer=Timer(receipt,torch.cuda.synchronize)
    begin=time.perf_counter()
    cm,pos,tri,norm,prepared=prepare(mesh,settings,timer,r["shared"])
    with timer.stage(r["gpu_stages"],"uv"):
        v,f,uv,vm,r["uv_stats"]=unwrap("xatlas",cm,pos,tri,settings["texture_size"])
        mapped_norm=norm[vm]
    payload=bake(mesh,prepared,(v,f,uv,mapped_norm),settings,timer,r["gpu_stages"],defer_host=True)
    payload.update(canonical_faces=tri.cpu().numpy(),mapped_faces=vm[f.long()].cpu().numpy(),
                   canonical_vertex_count=np.array(len(pos),dtype=np.int64))
    with timer.stage(r["gpu_stages"],"stage_uncompressed_npz"):
        path=out/r["payload"]
        # Stored ZIP members, no compression and no data conversion. Keep the
        # disk handoff bounded before a CPU process opens it.
        if sum(a.nbytes for a in payload.values())>500*(1<<20):
            raise RuntimeError("CPU handoff exceeds 500 MiB")
        np.savez(path,**payload)
        r["payload_bytes"]=path.stat().st_size
        if r["payload_bytes"]>512*(1<<20):raise RuntimeError("CPU handoff exceeds delivery bound")
        r["payload_sha256"]=digest_file(path)
    r["gpu_export_stage_seconds"]=time.perf_counter()-begin
    persist()
    return [r["payload"]]


def run_pair(mesh, out, settings, receipt, persist, *, xatlas_only=False):
    arms = ("xatlas",) if xatlas_only else ARMS
    import torch
    from export_quality import surface_probe,material_delta
    from wangp_runner import inspect_glb
    s = settings
    if not s["remesh"] or s["texture_size"]!=4096 or s["faces"]!=2000000:
        raise ValueError("Not the approved quality configuration")
    verify_export_source()
    r = receipt["export_ab"] = {"shared":{},"arms":{},"mode":"same_prepared_mesh","order":list(arms),"parallel_fill":xatlas_only}
    timer = Timer(receipt,torch.cuda.synchronize)
    r["raw_faces"] = int(len(mesh.faces))
    begin = time.perf_counter()
    cm,pos,tri,norm,prepared = prepare(mesh,s,timer,r["shared"])
    r["shared_seconds"] = time.perf_counter()-begin
    r["canonical_faces"] = int(len(tri))
    r["shared_unattributed_seconds"] = r["shared_seconds"]-sum(r["shared"].values())
    canonical_cpu = tri.cpu().numpy()
    persist()
    probes = []
    for arm in arms:
        receipt["active_export_arm"] = arm
        section = r["arms"][arm] = {"stages":{}}
        stages = section["stages"]
        start = time.perf_counter()
        with timer.stage(stages,"uv"):
            v,f,uv,vm,section["uv_stats"] = unwrap(arm,cm,pos,tri,s["texture_size"])
            mapped_norm = norm[vm]
        glb,surface,section["covered_texel_fraction"] = bake(mesh,prepared,(v,f,uv,mapped_norm),s,timer,stages,parallel=xatlas_only)
        with timer.stage(stages,"glb_encode_write"):
            glb.export(str(out/(arm+".glb")),extension_webp=False)
        section["arm_wall_seconds"] = time.perf_counter()-start
        section["unattributed_seconds"] = section["arm_wall_seconds"]-sum(stages.values())
        section["amortized_export_seconds"] = r["shared_seconds"] + section["arm_wall_seconds"]
        receipt["active_export_stage"] = arm+"_readback_and_quality"
        idx,tuv,maps = surface
        section["glb"] = inspect_glb(out/(arm+".glb"),require_native_camera=False,expected_pbr_maps=maps)
        section["pbr_pixels_exact_after_glb_readback"] = True
        section["geometry"],probe = surface_probe(canonical_cpu,vm[f.long()].cpu().numpy(),idx,tuv,maps,len(pos))
        probes.append(probe)
        if arm=="sprint3d" and section["geometry"]["missing_faces"]:
            raise RuntimeError("Sprint atlas dropped canonical geometry")
        del v,f,uv,vm,surface,idx,tuv,maps,glb,mapped_norm
        receipt.pop("active_export_stage",None)
        receipt.pop("active_export_arm",None)
        print("EXPORT_ARM",json.dumps(section),flush=True)
        persist()
    if xatlas_only:
        r["geometry_gate"] = r["arms"]["xatlas"]["geometry"]["missing_faces"] == 0
        persist()
        return ["xatlas.glb"]
    r["sampled_material_delta"] = material_delta(*probes)
    r["sampled_quality_gate"] = (
        all(a["geometry"]["matched_fraction"]>=.999 for a in r["arms"].values())
        and r["sampled_material_delta"]["matched_triangles"]>=min(1000,len(tri))
        and all(max(r["sampled_material_delta"][k]["mae_by_channel_0_255"])<=3.
                and max(r["sampled_material_delta"][k]["p95_by_channel_0_255"])<=12.
                for k in ("base_rgba","packed_roughness_metallic")))
    persist()
    return [arm+".glb" for arm in arms]
