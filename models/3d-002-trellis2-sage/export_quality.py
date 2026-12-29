"""Per-surface comparison: UV coordinates need not match across atlases."""
import numpy as np


def oriented_keys(faces, base):
    """Collision-free cyclic triangle keys; preserves orientation, not face order."""
    f = np.asarray(faces, dtype=np.int64)
    if not 1 < base <= 2_000_000 or len(f) == 0 or f.min() < 0 or f.max() >= base:
        raise ValueError("Face key domain invalid")
    j = f.argmin(axis=1)
    i = np.arange(len(f))
    return ((f[i, j] * base + f[i, (j+1)%3]) * base + f[i, (j+2)%3]), j


def surface_probe(canonical_faces, mapped_faces, uv_faces, texture_uv, maps, vertex_count,
                  max_samples=60_000):
    """Compare matched oriented triangles at deterministic barycentric points.

    Samples use the actual baked PNG pixels, not texture dimensions or hashes.
    The maps/texture_uv are in the pre-GLB raster convention (v=0: first row).
    """
    canonical, _ = oriented_keys(canonical_faces, vertex_count)
    keys, rotation = oriented_keys(mapped_faces, vertex_count)
    order = np.argsort(keys, kind="stable")
    sk = keys[order]
    match = np.searchsorted(sk, canonical).clip(0,len(sk)-1)
    present = sk[match] == canonical
    # Coincident duplicate faces have ambiguous texels; count and exclude them
    # from sampled comparisons, not from the coverage/geometry check.
    uniq, counts = np.unique(canonical,return_counts=True)
    ambiguous = np.union1d(uniq[counts>1], sk[1:][sk[1:]==sk[:-1]])
    if (~np.isin(sk, canonical)).any():
        raise ValueError("Atlas introduced triangles outside canonical geometry")
    sample = np.random.default_rng(42).choice(len(canonical), min(max_samples,len(canonical)),replace=False)
    valid = present[sample] & ~np.isin(canonical[sample],ambiguous)
    row = order[match[sample[valid]]]
    # Cyclic rotation puts the lowest original vertex ID first in either UV layout.
    idx = np.take_along_axis(uv_faces[row], (rotation[row,None]+np.arange(3))%3, axis=1)
    triangles = texture_uv[idx]
    if not np.isfinite(triangles).all():
        raise ValueError("Nonfinite texture UV")
    bary = np.asarray([[1/3]*3, [.80,.10,.10], [.10,.80,.10], [.10,.10,.80]], dtype=np.float32)
    uvs = np.einsum("qvc,bv->qbc",triangles.astype(np.float32),bary)
    values = []
    for pixels in maps:
        h,w = pixels.shape[:2]
        # Bilinear GLTF sampling, CLAMP at 0..1 to avoid crossing the texture edge.
        x = np.clip(uvs[...,0]*w-.5,0,w-1)
        y = np.clip(uvs[...,1]*h-.5,0,h-1)
        x0,y0 = x.astype(np.int32),y.astype(np.int32)
        x1,y1 = np.minimum(x0+1,w-1),np.minimum(y0+1,h-1)
        dx,dy = (x-x0)[...,None],(y-y0)[...,None]
        values.append(((pixels[y0,x0]*(1-dx)+pixels[y0,x1]*dx)*(1-dy)
                      +(pixels[y1,x0]*(1-dx)+pixels[y1,x1]*dx)*dy).astype(np.float32))
    return {"faces":len(keys),"ambiguous_oriented_keys":len(ambiguous),"matched_fraction":float(present.mean()),"missing_faces":int((~present).sum())}, (sample[valid],values)


def material_delta(first, second):
    ids,ia,ib = np.intersect1d(first[0],second[0],assume_unique=True,return_indices=True)
    if not len(ids):
        raise ValueError("No matched material samples")
    result = {"matched_triangles":len(ids),"samples_per_triangle":4}
    for label, a, b in zip(("base_rgba","packed_roughness_metallic"),first[1],second[1]):
        # Red is unpopulated in the packed MR map. Don't dilute its error.
        err = np.abs(a[ia]-b[ib])
        if label.startswith("packed"): err = err[...,1:3]
        result[label] = {"mae_by_channel_0_255":err.mean(axis=(0,1),dtype=np.float64).tolist(),
                         "p95_by_channel_0_255":np.percentile(err,95,axis=(0,1)).tolist()}
    return result
