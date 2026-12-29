"""Offline comparison of native single-mesh GLBs; NumPy only in this optional tool."""
import argparse
import hashlib
import io
import json
import mmap
from pathlib import Path
import struct

def open_mesh(path):
    import numpy as np
    from PIL import Image
    with Path(path).open("rb") as handle, mmap.mmap(handle.fileno(),0,access=mmap.ACCESS_READ) as raw:
        magic,version,length=struct.unpack_from("<4sII",raw,0)
        if (magic,version,length)!=(b"glTF",2,len(raw)):
            raise ValueError("Expected binary glTF 2.0")
        jlen,kind=struct.unpack_from("<I4s",raw,12)
        if kind!=b"JSON": raise ValueError("Missing glTF JSON")
        doc=json.loads(raw[20:20+jlen])
        pos=20+jlen+8
        if len(doc["meshes"])!=1 or len(doc["meshes"][0]["primitives"])!=1:
            raise ValueError("Expected native single-mesh GLB")
        prim=doc["meshes"][0]["primitives"][0]
        def accessor(index):
            a=doc["accessors"][index]
            v=doc["bufferViews"][a["bufferView"]]
            dtype={5126:"<f4",5125:"<u4",5123:"<u2",5121:"u1"}[a["componentType"]]
            cols={"SCALAR":1,"VEC2":2,"VEC3":3}[a["type"]]
            item=np.dtype(dtype).itemsize
            stride=v.get("byteStride",item*cols)
            start=pos+v.get("byteOffset",0)+a.get("byteOffset",0)
            return np.ndarray((a["count"],cols),dtype=dtype,buffer=raw,offset=start,strides=(stride,item)).copy()
        vertices=accessor(prim["attributes"]["POSITION"])
        faces=accessor(prim["indices"]).reshape(-1,3)
        uv=accessor(prim["attributes"]["TEXCOORD_0"])
        maps=doc["materials"][prim.get("material",0)]["pbrMetallicRoughness"]
        textures=[]
        for key in ("baseColorTexture","metallicRoughnessTexture"):
            image=doc["images"][doc["textures"][maps[key]["index"]]["source"]]
            view=doc["bufferViews"][image["bufferView"]]
            offset=pos+view.get("byteOffset",0)
            with Image.open(io.BytesIO(raw[offset:offset+view["byteLength"]])) as decoded:
                if decoded.size!=(4096,4096): raise ValueError("Expected 4K maps")
                textures.append(np.asarray(decoded.convert("RGB")).copy())
        camera=doc.get("asset",{}).get("extras",{}).get("wangp_object_camera")
    if not camera or not np.isfinite(vertices).all() or not np.isfinite(uv).all() or faces.max()>=len(vertices):
        raise ValueError("Invalid native mesh")
    return vertices,faces,uv,textures,camera

def summarize(mesh):
    import numpy as np
    vertices,faces,uv,textures,camera=mesh
    digest=hashlib.sha256()
    surface=0.0
    zero_area=0
    uv_area=0.0
    uv_zero=uv_positive=uv_negative=uv_subtexel=0
    for offset in range(0,len(faces),100000):
        f=faces[offset:offset+100000]
        tri=vertices[f]
        # Exact ordered triangle positions, independent of duplicated UV seam vertices.
        digest.update(tri.tobytes())
        area=np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=-1)*.5
        zero_area+=int((area==0).sum())
        surface+=float(area.sum(dtype=np.float64))
        u=uv[f]
        v1=u[:,1]-u[:,0]
        v2=u[:,2]-u[:,0]
        signed=(v1[:,0]*v2[:,1]-v1[:,1]*v2[:,0])*.5
        uv_area+=float(np.abs(signed).sum(dtype=np.float64))
        uv_zero+=int((signed==0).sum())
        uv_positive+=int((signed>0).sum())
        uv_negative+=int((signed<0).sum())
        uv_subtexel+=int((np.abs(signed)<1/(4096*4096)).sum())
    return {"faces":len(faces),"seam_vertices":len(vertices),"ordered_triangle_positions_sha256":digest.hexdigest(),
            "surface_area":surface,"zero_area_faces":zero_area,"uv_area_sum":uv_area,
            "uv_zero_area_faces":uv_zero,"uv_positive_faces":uv_positive,"uv_negative_faces":uv_negative,"uv_subtexel_faces":uv_subtexel,
            "uv_bounds":[float(uv.min()),float(uv.max())],"bounds":[vertices.min(0).tolist(),vertices.max(0).tolist()],
            "camera":camera}

def sample_surface(mesh,indices):
    import numpy as np
    vertices,faces,uv,textures,camera=mesh
    tri=faces[indices]
    centers=uv[tri].mean(1)
    pixel=np.clip((centers*4096).astype(np.int64),0,4095)
    return [tex[pixel[:,1],pixel[:,0]].astype(np.float32) for tex in textures]

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("baseline",type=Path)
    p.add_argument("candidate",type=Path)
    p.add_argument("--output",required=True,type=Path)
    args=p.parse_args(argv)
    if args.output.exists(): raise FileExistsError(args.output)
    import numpy as np
    old,new=open_mesh(args.baseline),open_mesh(args.candidate)
    a,b=summarize(old),summarize(new)
    same=a["ordered_triangle_positions_sha256"]==b["ordered_triangle_positions_sha256"]
    result={"baseline":a,"candidate":b,"ordered_triangle_geometry_exact":same,
            "camera_equal":a["camera"]==b["camera"]}
    if same:
        indices=np.arange(0,a["faces"],max(1,a["faces"]//100000))
        ca,cb=sample_surface(old,indices),sample_surface(new,indices)
        result["texture_centroid_mae_0_255"]={"base_color":float(np.abs(ca[0]-cb[0]).mean()),
                                               "metallic_roughness":float(np.abs(ca[1]-cb[1]).mean()),
                                               "samples":len(indices)}
    args.output.write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps(result))

if __name__=="__main__":
    main()
