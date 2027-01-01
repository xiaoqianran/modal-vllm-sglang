"""CPU reference for conservative observation admission before SUPRA material VAE.

Independent prototype; not invoked by production WanGP. Camera-z, unit object
cube, common image grid, UV normalized top-left and align_corners=False.
Source depth is correspondence evidence, not measured physical truth.
"""
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import maximum_filter, median_filter, minimum_filter


class ObservationNotTrusted(ValueError):
    """An opt-in quality lane must fail closed on unreliable input."""


@dataclass(frozen=True)
class DepthGate:
    keep: np.ndarray
    rejected: np.ndarray
    report: dict


def depth_admission(mesh_z, source_z, trusted, *, gap=0.02,
                    highpass=41, boundary_radius=16, min_fit=1000,
                    min_inlier_fraction=0.65, strict_absolute=True):
    """Fit positive affine source depth to canonical camera-z, reject local edge disagreement.

    Mesh depth must be a full first-hit depth map (NaN for missed rays).
    Trusted is the source alpha/silhouette or stricter confidence mask in that
    same grid. Fit uses paired finite-positive trusted pixels; invalid map or
    insufficient coverage/fit is a hard refusal, not an all-green result.
    A local residual guard checks both source and mesh depth edges. By
    default, the opt-in quality policy also rejects absolute disagreement
    beyond gap after affine fit; set strict_absolute=False for a diagnostic
    edge-only comparison that can miss broad or smooth disagreements.
    """
    mesh = np.asarray(mesh_z, dtype=np.float64)
    source = np.asarray(source_z, dtype=np.float64)
    trusted = np.asarray(trusted)
    if mesh.ndim != 2 or min(mesh.shape) < 2 or source.shape != mesh.shape:
        raise ObservationNotTrusted("camera-z maps must share a nonempty HW grid")
    if trusted.shape != mesh.shape or trusted.dtype != np.bool_:
        raise ObservationNotTrusted("trusted must be a same-grid boolean mask")
    if (not np.isfinite(gap) or gap <= 0 or type(highpass) is not int or
        highpass < 1 or highpass % 2 == 0 or type(boundary_radius) is not int or
        boundary_radius < 0 or type(min_fit) is not int or min_fit < 3 or
        not 0 < min_inlier_fraction <= 1 or type(strict_absolute) is not bool):
        raise ValueError("invalid depth admission policy")
    source_valid = np.isfinite(source) & (source > 0)
    mesh_valid = np.isfinite(mesh) & (mesh > 0)
    paired = trusted & source_valid & mesh_valid
    count = int(paired.sum())
    if count < min_fit or count < min_inlier_fraction * int(trusted.sum()):
        raise ObservationNotTrusted("insufficient paired trusted camera-z")
    x, y = source[paired], mesh[paired]
    keep_fit = np.ones(count, dtype=bool)
    for i in range(3):
        a, b = x[keep_fit], y[keep_fit]
        if a.size < min_fit or a.size < min_inlier_fraction * count:
            raise ObservationNotTrusted("insufficient robust fit inliers")
        ax, by = a.mean(), b.mean()
        dx, dy = a - ax, b - by
        variance = np.mean(dx * dx)
        if np.ptp(a) <= 1e-6 * max(np.abs(a).max(), 1) or variance <= np.finfo(float).eps * max(ax * ax, 1):
            raise ObservationNotTrusted("degenerate source depth span")
        # A degenerate mesh is equally ambiguous even with nonconstant source.
        if np.ptp(b) <= 1e-6 * max(np.abs(b).max(), 1):
            raise ObservationNotTrusted("degenerate mesh depth span")
        scale = np.mean(dx * dy) / variance
        offset = by - scale * ax
        if not np.isfinite(scale) or not np.isfinite(offset) or scale <= 0:
            raise ObservationNotTrusted("nonpositive or invalid affine fit")
        residual = np.abs(y - (scale * x + offset))
        if not np.isfinite(residual).all():
            raise ObservationNotTrusted("nonfinite fit residual")
        if i < 2:
            cutoff = np.percentile(residual, 80) + 64 * np.finfo(float).eps * max(np.abs(y).max(), 1)
            keep_fit = residual <= cutoff
    median_error = float(np.median(residual))
    if median_error > gap:
        raise ObservationNotTrusted("global paired residual exceeds quality gate")
    # Do not admit unknown depth from either side. This is deliberately
    # stricter than upstream's optional gate (which falls back on bad fit).
    fitted = np.full(mesh.shape, np.nan)
    fitted[source_valid] = scale * source[source_valid] + offset
    valid = paired & np.isfinite(fitted) & (fitted > 0)
    if int(valid.sum()) != count:
        raise ObservationNotTrusted("nonpositive fitted depth")
    field = np.zeros(mesh.shape)
    field[valid] = mesh[valid] - fitted[valid]
    smooth = median_filter(field, size=highpass)
    def depth_edges(values, good):
        local_max = maximum_filter(np.where(good, values, -np.inf), size=3, mode="constant", cval=-np.inf)
        local_min = minimum_filter(np.where(good, values, np.inf), size=3, mode="constant", cval=np.inf)
        finite = good & np.isfinite(local_max) & np.isfinite(local_min)
        edge = np.zeros(mesh.shape, dtype=bool)
        edge[finite] = (local_max[finite] - local_min[finite]) > gap
        return edge

    # Checking only source edges misses geometry-only occluders. Checking
    # just the high-pass residual can still miss the middle of a broad band.
    source_edge = depth_edges(fitted, source_valid & np.isfinite(fitted) & (fitted > 0))
    mesh_edge = depth_edges(mesh, mesh_valid)
    edge = source_edge | mesh_edge
    near = maximum_filter(edge, size=2 * boundary_radius + 1, mode="constant", cval=False)
    local_rejected = valid & near & (np.abs(field - smooth) > gap)
    absolute_rejected = valid & (np.abs(field) > gap) if strict_absolute else np.zeros_like(valid)
    rejected = local_rejected | absolute_rejected
    final = valid & ~rejected
    if int(final.sum()) < min_fit or int(final.sum()) < min_inlier_fraction * count:
        raise ObservationNotTrusted("depth gate leaves inadequate valid coverage")
    return DepthGate(final, rejected, dict(trusted_pixels=int(trusted.sum()), paired_pixels=count,
        scale=float(scale), offset=float(offset), median_absolute_residual=median_error,
        edge_pixels=int(edge.sum()), source_edge_pixels=int(source_edge.sum()),
        mesh_edge_pixels=int(mesh_edge.sum()), strict_absolute=strict_absolute,
        rejected_local=int(local_rejected.sum()), rejected_absolute=int(absolute_rejected.sum()),
        rejected_depth=int(rejected.sum()),
        invalid_or_missed=int((trusted & ~valid).sum()), retained=int(final.sum())))


def footprint_safe(keep, uv, *, tolerance=1e-6):
    """NumPy oracle for actual bilinear material sampler's source contribution.

    Equivalent to sampling an unsafe mask with torch grid_sample using
    align_corners=False, padding_mode=border, then thresholding at tolerance,
    with the additional refusal of nonfinite or outside [0,1] projected UV.
    A pixel with zero bilinear weight cannot contaminate the sample. By
    default total unsafe contribution <= 1e-6 is tolerated for floating-
    point parity; this is not a mathematically zero contribution guarantee.
    """
    keep, uv = np.asarray(keep), np.asarray(uv, dtype=np.float64)
    if keep.ndim != 2 or min(keep.shape) < 2 or keep.dtype != np.bool_:
        raise ValueError("keep must be HW bool")
    if uv.ndim != 2 or uv.shape[1] != 2:
        raise ValueError("uv must be N x 2")
    if not np.isfinite(tolerance) or not 0 <= tolerance <= 1e-5:
        raise ValueError("invalid footprint tolerance")
    out = np.zeros(uv.shape[0], dtype=bool)
    good = np.isfinite(uv).all(axis=1) & ((uv >= 0) & (uv <= 1)).all(axis=1)
    x = uv[good, 0] * keep.shape[1] - 0.5
    y = uv[good, 1] * keep.shape[0] - 0.5
    xi, yi = np.floor(x).astype(np.int64), np.floor(y).astype(np.int64)
    fx, fy = x - xi, y - yi
    unsafe = np.zeros(x.shape, dtype=np.float64)
    for ox, wx in ((0, 1-fx), (1, fx)):
        for oy, wy in ((0, 1-fy), (1, fy)):
            col = np.clip(xi + ox, 0, keep.shape[1]-1)
            row = np.clip(yi + oy, 0, keep.shape[0]-1)
            unsafe += (wx * wy) * (~keep[row, col])
    out[good] = unsafe <= tolerance
    return out


def observe_owners(owner_rows, admitted, depth_keep, surface_uv):
    """Filter ray owners BEFORE dedup then reject unsafe voxel-center sampling.

    owner_rows: HW integer surface-row IDs (-1 miss) matched to first-hit DDA.
    admitted: prior per-ray geometry/alpha gate; depth_keep: proven source mask.
    surface_uv: actual N x 2 sampling locations for those same voxel rows.
    """
    owners, prior, safe = np.asarray(owner_rows), np.asarray(admitted), np.asarray(depth_keep)
    uv = np.asarray(surface_uv)
    if (owners.ndim != 2 or owners.dtype.kind not in "iu" or
        prior.shape != owners.shape or safe.shape != owners.shape or
        prior.dtype != np.bool_ or safe.dtype != np.bool_ or
        uv.ndim != 2 or uv.shape[1] != 2):
        raise ValueError("mismatched DDA owner/admission/sampling grids")
    if (owners < -1).any() or (owners >= len(uv)).any():
        raise ValueError("first-hit owner index outside surface support")
    retained_rays = (owners >= 0) & prior & safe
    rows = np.unique(owners[retained_rays]).astype(np.int64)
    selected = np.zeros(len(uv), dtype=bool)
    selected[rows] = footprint_safe(safe, uv[rows])
    if not selected.any():
        raise ObservationNotTrusted("no safe surface samples remain")
    receipt = dict(prior_rays=int(((owners >= 0) & prior).sum()),
                   retained_rays=int(retained_rays.sum()), unique_before_footprint=len(rows),
                   rejected_footprint=int(len(rows)-selected.sum()), observed_voxels=int(selected.sum()))
    return selected, receipt
