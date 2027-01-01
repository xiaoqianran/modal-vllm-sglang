"""Area-weighted raw PBR texture audit for generated indexed GLBs, not a render."""
import argparse
import hashlib
import io
import json
import struct
from pathlib import Path

import numpy as np
from PIL import Image

MAX_BYTES = 512 * 1024**2


def pct(x):
    return float(np.mean(x)*100)


def stats(x):
    return np.quantile(x,[0,.05,.25,.5,.75,.95,1]).tolist()


def read(path, samples=250000):
    if path.stat().st_size>MAX_BYTES or not 1<=samples<=1000000:
        raise ValueError("Audit resource bound")
    data=path.read_bytes()
    magic,version,size=struct.unpack_from("<4sII",data)
    if magic!=b'glTF' or version!=2 or size!=len(data):
        raise ValueError("Invalid GLB")
    n,typ=struct.unpack_from("<I4s",data,12)
    bn,btyp=struct.unpack_from("<I4s",data,20+n)
    if typ!=b"JSON" or btyp!=b"BIN\0" or len(data)!=28+n+bn:
        raise ValueError("Unexpected GLB chunk contract")
    doc=json.loads(data[20:20+n]); blob=memoryview(data)[28+n:]
    def accessor(i):
        a=doc["accessors"][i];v=doc["bufferViews"][a["bufferView"]]
        if a.get("sparse") or a.get("normalized") or v.get("buffer",0)!=0:
            raise ValueError("Unsupported sparse/normalized accessor")
        dims={"SCALAR":1,"VEC2":2,"VEC3":3}[a["type"]]
        dt=np.dtype({5126:"<f4",5125:"<u4",5123:"<u2",5121:"u1"}[a["componentType"]])
        offset=v.get("byteOffset",0)+a.get("byteOffset",0)
        return np.ndarray((a["count"],dims),dtype=dt,buffer=blob,offset=offset,
                          strides=(v.get("byteStride",dims*dt.itemsize),dt.itemsize))
    def texture(i,mode):
        t=doc["textures"][i]
        src=t.get("source",t.get("extensions",{}).get("EXT_texture_webp",{}).get("source"))
        im=doc["images"][src];v=doc["bufferViews"][im["bufferView"]];o=v.get("byteOffset",0)
        if v.get("buffer",0)!=0 or o<0 or o+v["byteLength"]>len(blob):
            raise ValueError("Image outside BIN")
        payload=blob[o:o+v["byteLength"]]
        with Image.open(io.BytesIO(payload)) as image:
            if image.width*image.height>4096**2:raise ValueError("Texture size bound")
            pixels=np.array(image.convert(mode))
        sampler=doc.get("samplers",[])[t["sampler"]] if "sampler" in t else {}
        return pixels,hashlib.sha256(payload).hexdigest(),sampler
    def nearest(im,uv,sampler):
        def wrap(x,mode):
            if mode==10497:return x%1
            if mode==33071:return np.clip(x,0,np.nextafter(1.,0.))
            if mode==33648:return np.clip(1-np.abs(x%2-1),0,np.nextafter(1.,0.))
            raise ValueError("Unknown UV sampler wrap")
        xy=np.stack([wrap(uv[:,0],sampler.get("wrapS",10497)),wrap(uv[:,1],sampler.get("wrapT",10497))],axis=1)
        xy=np.minimum(np.floor(xy*[im.shape[1],im.shape[0]]).astype(int),[im.shape[1]-1,im.shape[0]-1])
        return im[xy[:,1],xy[:,0]].astype(np.float32)/255
    primitives=[p for m in doc["meshes"] for p in m["primitives"]]
    if not 1<=len(primitives)<=32:raise ValueError("Primitive-count bound")
    rng=np.random.default_rng(20270101);results=[]
    for p in primitives:
        if p.get("mode",4)!=4:raise ValueError("Nontriangle primitive")
        verts=accessor(p["attributes"]["POSITION"]);uv=accessor(p["attributes"]["TEXCOORD_0"])
        idx=accessor(p["indices"]).reshape(-1,3)
        if idx.size>24_000_000 or idx.min()<0 or idx.max()>=len(verts) or idx.max()>=len(uv):
            raise ValueError("Invalid or oversized indices")
        tri=verts[idx]
        area=np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1)*.5
        total=area.sum(dtype=np.float64)
        if not np.isfinite(total) or total<=0:raise ValueError("Bad surface area")
        chosen=rng.choice(len(area),size=samples,p=area.astype(np.float64)/total)
        del tri
        tuv=uv[idx[chosen]]
        b=rng.random((len(chosen),2)); flip=b.sum(axis=1)>1; b[flip]=1-b[flip]
        q=tuv[:,0]+b[:,0,None]*(tuv[:,1]-tuv[:,0])+b[:,1,None]*(tuv[:,2]-tuv[:,0])
        mat=doc["materials"][p["material"]];pbr=mat["pbrMetallicRoughness"]
        for field in ("baseColorTexture","metallicRoughnessTexture"):
            if pbr[field].get("texCoord",0)!=0 or pbr[field].get("extensions"):
                raise ValueError("Unsupported material UV mapping")
        rgb,rgbsha,rs=texture(pbr["baseColorTexture"]["index"],"RGBA")
        mr,mrsha,ms=texture(pbr["metallicRoughnessTexture"]["index"],"RGB")
        c=nearest(rgb,q,rs);m=nearest(mr,q,ms)
        luma=c[:,:3]@[.2126,.7152,.0722];alpha=c[:,3]
        rgb_zero=c[:,:3].max(1)<=1/255
        zero=rgb_zero&(alpha<=1/255)&(m[:,1]<=1/255)&(m[:,2]<=1/255)
        dark=luma<.15
        results.append(dict(area=float(total),faces=len(idx),material=mat,base_color_sha=rgbsha,mr_sha=mrsha,
            luma_quantiles=stats(luma),alpha_quantiles=stats(alpha),rough_quantiles=stats(m[:,1]),metal_quantiles=stats(m[:,2]),
            dark_pct=pct(dark),alpha_zero_pct=pct(alpha<=1/255),rgb_zero_pct=pct(rgb_zero),all6_zero_pct=pct(zero),
            dark_and_alpha95_pct=pct(dark&(alpha>.95)),dark_and_alpha0_pct=pct(dark&(alpha<=1/255))))
    return dict(path=path.name,sha256=hashlib.sha256(data).hexdigest(),samples_per_primitive=samples,
        note="Native mesh local surface area, encoded nearest RGB texels, no lighting or material-factor multiplication; OPAQUE alpha is only diagnostic evidence",primitives=results)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files",type=Path,nargs="+")
    parser.add_argument("--samples",type=int,default=250000)
    args=parser.parse_args()
    print(json.dumps([read(path,args.samples) for path in args.files],indent=2))
