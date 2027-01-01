"""Opt-in O-Voxel material evidence. Never changes the sampled result or repairs colors.

Runtime hooks cover the pinned TRELLIS and BLIP exporters; guard against ABI changes.
Only diagnostic runs allocate a bounded extra occupancy query and local NPZ files.
"""
from __future__ import annotations

import contextlib
import hashlib
import inspect
import io
import json
import struct
from pathlib import Path

import numpy as np

SCHEMA = "ovoxel-material-diagnostic-v1"
MAX_SAMPLE = 65536
MAX_RAW_BYTES = 384 * 1024**2
LAYOUT = {"base_color": slice(0, 3), "metallic": slice(3, 4),
          "roughness": slice(4, 5), "alpha": slice(5, 6)}


def signature():
    return hashlib.sha256(Path(__file__).read_bytes().replace(b"\r\n",b"\n")).hexdigest()


def diagnostic_gate():
    import importlib.metadata as md
    exporter=md.distribution("o-voxel").locate_file("o_voxel/postprocess.py")
    if not Path(exporter).is_file():raise RuntimeError("Missing O-Voxel exporter")
    return {"schema":SCHEMA,"adapter_sha256":signature(),"exporter_sha256":hashlib.sha256(Path(exporter).read_bytes()).hexdigest(),"max_sample":MAX_SAMPLE,"max_raw_bytes":MAX_RAW_BYTES}


def sample_indices(n, maximum=MAX_SAMPLE):
    if n < 1 or maximum < 1:
        raise ValueError("Empty material sampling domain")
    # Deterministic stratified indices without RNG state mutation.
    return np.arange(min(n, maximum), dtype=np.int64) * n // min(n, maximum)


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def finite(array):
    if not np.isfinite(array).all():
        raise ValueError("Non-finite material diagnostic input")
    return array


def summarize(raw, sampled, support):
    raw, sampled, support = map(finite, map(np.asarray, (raw, sampled, support)))
    if raw.ndim != 2 or raw.shape[1] != 6 or sampled.ndim != 2 or sampled.shape[1] != 6 or support.shape != (len(sampled),) or not len(raw) or not len(sampled):
        raise ValueError("Expected raw and sampled Nx6 PBR and N support")
    if np.any((support < -1e-5) | (support > 1.001)):
        raise ValueError("Unexpected unit support probe")
    hit = support > .999
    miss = support < 1e-6
    light = lambda x: x[:, :3].astype(np.float64) @ [.2126, .7152, .0722]
    def quant(x):
        return np.quantile(x, [.05,.5,.95]).tolist() if len(x) else None
    luma = light(sampled)
    return {"raw_rgb_luma_p05_p50_p95":quant(light(raw)),
            "sampled_rgb_luma_p05_p50_p95":quant(luma),
            "hit_rgb_luma_p05_p50_p95":quant(luma[hit]),
            "support_hit_fraction":float(hit.mean()),"support_miss_fraction":float(miss.mean()),
            "support_partial_fraction":float((~(hit|miss)).mean()),
            "dark_hit_fraction":float(((luma < .15)&hit).mean()),
            "dark_miss_fraction":float(((luma < .15)&miss).mean()),
            "raw_channel_min":raw.min(0).tolist(),"raw_channel_max":raw.max(0).tolist()}


class TorchBridge:
    """Small injectable boundary; test the wrapper with a pure CPU sample oracle."""
    @staticmethod
    def take_rows(x, indices):
        import torch
        return x.index_select(0, torch.as_tensor(indices, device=x.device, dtype=torch.long))

    @staticmethod
    def take_queries(x, indices):
        import torch
        return x.index_select(1, torch.as_tensor(indices, device=x.device, dtype=torch.long))

    @staticmethod
    def array(x):
        # Native fp16/fp32 remain exact after conversion; BF16 cannot be represented in numpy.
        t=x.detach().cpu()
        return (t.float() if str(t.dtype)=="torch.bfloat16" else t).numpy().copy()

    @staticmethod
    def nbytes(x):
        return x.numel()*max(x.element_size(),4 if str(x.dtype)=="torch.bfloat16" else x.element_size())

    @staticmethod
    def unit_like(x):
        # Use equal channel count to avoid channel-dependent kernel dispatch.
        return x.new_ones(x.shape)



def array_archive(path, arrays, *, bridge=None, cap=128*1024**2):
    """Bounded exact latent/conditioning snapshot; BF16 values expanded exactly to float32."""
    bridge=bridge or TorchBridge();path=Path(path)
    if path.exists():raise FileExistsError(path)
    if not arrays or sum(bridge.nbytes(x) for x in arrays.values())>cap:
        raise ValueError("Latent capture exceeds bound")
    data={k:finite(bridge.array(v)) for k,v in arrays.items()}
    np.savez(path,**data)
    return {"sha256":digest(path),"bytes":path.stat().st_size,
            "dtype":{k:str(v.dtype) for k,v in arrays.items()},
            "array_shape":{k:list(v.shape) for k,v in arrays.items()}}


@contextlib.contextmanager
def trellis_texture_state(pipe,path,*,bridge=None,rng=None):
    """Capture the exact texture-only sampling inputs. No random draw is introduced."""
    bridge=bridge or TorchBridge()
    if rng is None:
        import torch
        rng=lambda:{"cpu_rng":torch.get_rng_state(),"cuda_rng":torch.cuda.get_rng_state()}
    saved={};old=pipe.sample_tex_slat
    def record(cond,flow_model,shape_slat,sampler_params=None):
        params={} if sampler_params is None else sampler_params
        if saved or set(cond)!={"cond","neg_cond"}:raise RuntimeError("Unexpected texture conditioning call")
        # Copy input evidence immediately, before the sampler can mutate any state.
        inputs={**cond,"shape_coords":shape_slat.coords,"shape_feats":shape_slat.feats,**rng()}
        # Capturing inputs must not interfere with torch RNG consumption.
        if sum(bridge.nbytes(v) for v in inputs.values())>128*1024**2:raise ValueError("Texture sampling inputs exceed bound")
        arrays={k:bridge.array(v) for k,v in inputs.items()}
        before_size=sum(a.nbytes for a in arrays.values())
        if before_size>128*1024**2:raise ValueError("Texture sampling inputs exceed bound")
        out=old(cond,flow_model,shape_slat,params)
        arrays.update(tex_coords=bridge.array(out.coords),tex_feats=bridge.array(out.feats))
        if sum(a.nbytes for a in arrays.values())>128*1024**2:raise ValueError("Texture state exceeds bound")
        path_=Path(path)
        if path_.exists():raise FileExistsError(path_)
        np.savez(path_,**{k:finite(v) for k,v in arrays.items()})
        saved.update(sha256=digest(path_),bytes=path_.stat().st_size,
                     dtype={**{k:str(v.dtype) for k,v in inputs.items()},"tex_coords":str(out.coords.dtype),"tex_feats":str(out.feats.dtype)},
                     array_shape={k:list(v.shape) for k,v in arrays.items()},
                     sampler_params={**pipe.tex_slat_sampler_params,**params})
        return out
    pipe.sample_tex_slat=record
    try:
        yield saved
    finally:
        pipe.sample_tex_slat=old
    if not saved:raise RuntimeError("Missing requested texture-only state capture")


class _InpaintProxy:
    def __init__(self, module, capture):
        self.module=module;self.capture=capture
    def __getattr__(self, name):
        return getattr(self.module, name)
    def inpaint(self, image, bad, *args, **kwargs):
        capture=self.capture
        index=len(capture.channels)
        if index>=4 or capture.sample_ids is None:
            raise RuntimeError("Unexpected material inpaint order")
        x=np.asarray(image); mask=np.asarray(bad)
        if mask.ndim!=2 or x.shape[:2]!=mask.shape:
            raise RuntimeError("Bad inpaint mask dimensions")
        if index==0:
            if x.ndim!=3 or x.shape[-1]!=3 or x.dtype!=np.uint8:
                raise RuntimeError("Expected baseColor first")
            valid=np.flatnonzero(mask.reshape(-1)==0)
            if len(valid)!=capture.query_count:
                raise RuntimeError("UV coverage differs from ordered sample count")
            capture.mask=mask.copy()
            capture.pixel_ids=valid[capture.sample_ids]
        elif not np.array_equal(mask,capture.mask) or x.ndim not in (2,3) or (x.ndim==3 and x.shape[2]!=1) or x.dtype!=np.uint8:
            raise RuntimeError("Mismatched material inpaint mask/channel")
        pixel_ids=capture.pixel_ids
        channels=capture.channels
        expected_slices=(slice(0,3),slice(3,4),slice(4,5),slice(5,6))
        q=(x.reshape(-1,3) if index==0 else x.reshape(-1,1))[pixel_ids].copy()
        expected=np.clip(capture.sampled[:,expected_slices[index]].astype(np.float32)*255,0,255).astype(np.uint8)
        # Actual exporter casts after sampling. Confirms sample ordering and channel layout.
        if not np.array_equal(q,expected):
            raise RuntimeError("Ordered sample does not match pre-inpaint texels")
        out=self.module.inpaint(image,bad,*args,**kwargs)
        filled=(out.reshape(-1,3) if index==0 else out.reshape(-1,1))[pixel_ids].copy()
        if not np.array_equal(q,filled):
            raise RuntimeError("Inpainting changed a covered material texel")
        channels.append((q,filled))
        return out


class Capture:
    def __init__(self, outdir, prefix, *, bridge=None, cap=MAX_RAW_BYTES, maximum=MAX_SAMPLE):
        if '/' in prefix or '\\' in prefix or not prefix or cap<0 or not 1<=maximum<=MAX_SAMPLE:
            raise ValueError("Bad capture prefix or bound")
        self.outdir=Path(outdir);self.prefix=prefix
        self.bridge=bridge or TorchBridge();self.cap=cap
        self.maximum=maximum
        self.sample_ids=None;self.channels=[]
        self.mask=None;self.pixel_ids=None;self.query_count=None
        self.raw_path=None

    def wrap(self, sample):
        def observed(feats,coords,shape,grid,mode="trilinear"):
            if self.sample_ids is not None or mode!="trilinear" or feats.shape[1]!=6 or coords.shape[1]!=4 or grid.ndim!=3 or grid.shape[0]!=1 or grid.shape[2]!=3:
                raise RuntimeError("Unexpected material sampling signature or second invocation")
            b=self.bridge
            self.sample_ids=sample_indices(grid.shape[1],self.maximum)
            self.query_count=int(grid.shape[1])
            # Original unmodified sample. All diagnostics are separate queries.
            result=sample(feats,coords,shape,grid,mode=mode)
            if result.shape!=(1,self.query_count,6) or len(feats)!=len(coords):
                raise RuntimeError("Unexpected sample/voxel shape")
            small_grid=b.take_queries(grid,self.sample_ids)
            self.sampled=finite(b.array(b.take_queries(result,self.sample_ids))[0])
            self.query=finite(b.array(small_grid)[0])
            # Ones sampled with identical coordinates and support, not inferred from alpha/RGB.
            unit=finite(b.array(sample(b.unit_like(feats),coords,shape,small_grid,mode=mode))[0])
            if unit.shape!=self.sampled.shape or not np.allclose(unit,unit[:,0,None],rtol=0,atol=1e-4):
                raise RuntimeError("Inconsistent unit support channels")
            self.support=unit[:,0]
            idx=sample_indices(len(feats),self.maximum)
            self.raw=finite(b.array(b.take_rows(feats,idx)))
            self.raw_coords=b.array(b.take_rows(coords,idx))
            self.shape=[int(v) for v in shape]
            self.raw_count=len(feats); self.raw_dtype=str(feats.dtype)
            if b.nbytes(feats)+b.nbytes(coords)<=self.cap:
                self.raw_path=self.outdir/(self.prefix+"-raw-voxels.npz")
                if self.raw_path.exists():raise FileExistsError(self.raw_path)
                np.savez(self.raw_path,attrs=finite(b.array(feats)),coords=b.array(coords),shape=np.array(self.shape))
            return result
        return observed

    @contextlib.contextmanager
    def instrument(self, module):
        sample=module.grid_sample_3d
        cv2=module.cv2
        self.source=hashlib.sha256(Path(inspect.getfile(module)).read_bytes()).hexdigest()
        self.outdir.mkdir(parents=True,exist_ok=True)
        module.grid_sample_3d=self.wrap(sample)
        module.cv2=_InpaintProxy(cv2,self)
        try:
            yield self
        finally:
            module.grid_sample_3d=sample
            module.cv2=cv2
        if self.sample_ids is None or len(self.channels)!=4:
            raise RuntimeError("Exporter no longer matches diagnostic contract")

    def finish(self, glb):
        if len(self.channels)!=4 or self.mask is None:
            raise RuntimeError("Incomplete export capture")
        from PIL import Image
        glb=Path(glb)
        with glb.open("rb") as f:
            magic,version,total=struct.unpack("<4sII",f.read(12))
            if magic!=b"glTF" or version!=2 or total!=glb.stat().st_size:raise ValueError("Bad GLB")
            n,typ=struct.unpack("<I4s",f.read(8))
            if typ!=b"JSON":raise ValueError("Bad JSON chunk")
            doc=json.loads(f.read(n))
            bn,btyp=struct.unpack("<I4s",f.read(8))
            if btyp!=b"BIN\x00":raise ValueError("Bad BIN chunk")
            start=f.tell()
            def readmap(key):
                # BLIP can split alpha materials, but both primitives must share the same maps.
                ids={m["pbrMetallicRoughness"][key]["index"] for m in doc["materials"]}
                if len(ids)!=1:raise ValueError("Unexpected multiple PBR maps")
                tex=doc["textures"][ids.pop()]
                iid=tex.get("source",tex.get("extensions",{}).get("EXT_texture_webp",{}).get("source"))
                im=doc["images"][iid];v=doc["bufferViews"][im["bufferView"]]
                off=v.get("byteOffset",0); length=v["byteLength"]
                if off<0 or off+length>bn:raise ValueError("Image outside GLB BIN chunk")
                f.seek(start+off)
                with Image.open(io.BytesIO(f.read(length))) as image:
                    arr=np.asarray(image.convert("RGBA" if key=="baseColorTexture" else "RGB"))
                    if arr.shape[:2]!=self.mask.shape:raise ValueError("Unexpected atlas dimensions")
                    return arr.reshape(-1,arr.shape[2])[self.pixel_ids].copy(), im.get("mimeType")
            rgba,base_mime=readmap("baseColorTexture")
            mr,mr_mime=readmap("metallicRoughnessTexture")
        expected=np.concatenate([self.channels[i][1] for i in range(4)],axis=1)
        actual=np.concatenate([rgba[:,:3],mr[:,2:3],mr[:,1:2],rgba[:,3:4]],axis=1)
        err=np.abs(expected.astype(np.int16)-actual.astype(np.int16))
        # A difference is evidence, not a correction. WebP may be lossy.
        summary=summarize(self.raw,self.sampled,self.support)
        summary.update(schema=SCHEMA,exporter_sha256=self.source,query_count=self.query_count,
                       sampled_query_count=len(self.sample_ids),raw_voxel_count=self.raw_count,
                       raw_dtype=self.raw_dtype,raw_full_capture=self.raw_path is not None,
                       inpaint_observed_exact=True,glb_mime=[base_mime,mr_mime],
                       glb_channel_mae=err.mean(0).tolist(),glb_channel_max_error=err.max(0).tolist(),
                       glb_sha256=digest(glb),shape=self.shape)
        path=self.outdir/(self.prefix+"-sampled-material.npz")
        if path.exists():raise FileExistsError(path)
        np.savez(path,raw_sample=self.raw,raw_sample_coords=self.raw_coords,query=self.query,
                 sample_ids=self.sample_ids,pixel_ids=self.pixel_ids,sampled=self.sampled,
                 unit_support=self.support,expected=expected,glb=actual)
        paths=[path]+([self.raw_path] if self.raw_path is not None else [])
        summary["artifacts"]={p.name:{"sha256":digest(p),"bytes":p.stat().st_size} for p in paths}
        return summary


def cpu_replay(attrs, coords, shape, query):
    """Independent NumPy implementation of FlexGEMM normalized sparse trilinear sampling.
    Accepts the exact capture (single object batch 0, XYZ voxel-space queries).
    Does not impersonate a CUDA kernel and reports numerical differences separately.
    """
    attrs=finite(np.asarray(attrs)); coords=np.asarray(coords);query=finite(np.asarray(query))
    shape=tuple(int(x) for x in shape)
    if len(shape)!=5 or shape[:2]!=(1,6) or min(shape[2:])<1 or max(shape[2:])>65536:
        raise ValueError("Expected [1,6,W,H,D] sparse domain")
    if attrs.ndim!=2 or attrs.shape[1]!=6 or coords.shape!=(len(attrs),4) or coords.dtype.kind not in "iu" or not len(attrs) or query.ndim!=2 or query.shape[1]!=3 or not 1<=len(query)<=MAX_SAMPLE:
        raise ValueError("Invalid sparse replay arrays")
    w,h,d=shape[2:]
    if np.any(coords[:,0]) or np.any(coords[:,1:]<0) or np.any(coords[:,1:]>=np.array([w,h,d])):
        raise ValueError("Sparse coordinates outside shape or not batch 0")
    # 64-bit ravel, matching exact CUDA implementation. Sort once and search neighbors.
    xyz=coords[:,1:].astype(np.int64)
    keys=(xyz[:,0]*h+xyz[:,1])*d+xyz[:,2]
    order=np.argsort(keys); keys=keys[order]
    if np.any(keys[1:]==keys[:-1]):raise ValueError("Duplicate sparse coords")
    begin=np.floor(query-.5).astype(np.int64)
    sums=np.zeros((len(query),6),dtype=np.float64); mass=np.zeros(len(query),dtype=np.float64)
    for i in range(8):
        n=begin+[i&1,(i>>1)&1,(i>>2)&1]
        ok=np.all((n>=0)&(n<np.array([w,h,d])),axis=1)
        k=(n[:,0]*h+n[:,1])*d+n[:,2]
        j=np.searchsorted(keys,k).clip(0,len(keys)-1)
        ok &= keys[j]==k
        weight=(1-np.abs(query[ok]-n[ok]-.5)).prod(axis=1)
        sums[ok]+=weight[:,None]*attrs[order[j[ok]]]
        mass[ok]+=weight
    denom=np.maximum(mass,1e-12)
    return sums/denom[:,None],mass/denom


def replay_files(raw_path,sampled_path):
    with np.load(raw_path,allow_pickle=False) as raw,np.load(sampled_path,allow_pickle=False) as sampled:
        cpu,unit=cpu_replay(raw["attrs"],raw["coords"],raw["shape"],sampled["query"])
        before=sampled["sampled"].astype(np.float64)
        support=sampled["unit_support"].astype(np.float64)
        if before.shape!=cpu.shape or support.shape!=unit.shape:raise ValueError("Capture size mismatch")
        err=np.abs(cpu-before)
        return {"raw_sha256":digest(raw_path),"sampled_sha256":digest(sampled_path),"queries":len(cpu),
                "cpu_vs_runtime_hit_mask_equal":bool(np.array_equal(unit>.999,support>.999)),
                "cpu_vs_runtime_support_max_abs":float(np.abs(unit-support).max()),
                "cpu_vs_runtime_channel_max_abs":err.max(axis=0).tolist(),
                "cpu_vs_runtime_channel_mae":err.mean(axis=0).tolist(),
                "note":"Independent CPU sparse sample replay, not full bake or latent-model reproduction"}


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw",type=Path,required=True)
    parser.add_argument("--sample",type=Path,required=True)
    args=parser.parse_args()
    print(json.dumps(replay_files(args.raw,args.sample),indent=2))
