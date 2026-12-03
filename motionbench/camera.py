"""Background similarity fitting and first-frame motion compensation."""
from __future__ import annotations

import numpy as np

CONVENTION = "inverse_similarity_v1"
CENTER = np.array([224.0, 128.0])


def similarity(p, q):
    p, q = np.asarray(p, np.float64), np.asarray(q, np.float64)
    mp, mq = p.mean(0), q.mean(0)
    P, Q = p - mp, q - mq
    variance = (P ** 2).sum()
    if variance < 1e-9:
        raise ValueError("degenerate camera points")
    U, S, Vt = np.linalg.svd(Q.T @ P)
    d = np.sign(np.linalg.det(U @ Vt))
    R = U @ np.diag([1, d]) @ Vt
    s = (S * [1, d]).sum() / variance
    if not np.isfinite(s) or s <= 1e-8:
        raise ValueError("degenerate camera scale")
    t = mq - s * R @ mp
    residual = np.linalg.norm(p @ (s * R).T + t - q, axis=-1)
    return s, float(np.degrees(np.arctan2(R[1, 0], R[0, 0]))), t, residual, R


def fit_similarity(p, q, *, iters=4, min_points=8):
    p, q = np.asarray(p, np.float64), np.asarray(q, np.float64)
    finite = np.isfinite(p).all(-1) & np.isfinite(q).all(-1)
    p, q = p[finite], q[finite]
    keep = np.ones(len(p), bool)
    try:
        for _ in range(iters):
            if keep.sum() < min_points:
                return None, int(keep.sum())
            s, _, t, _, R = similarity(p[keep], q[keep])
            residual = np.linalg.norm(p @ (s * R).T + t - q, axis=-1)
            new = keep & (residual <= max(3.0, 1.5 * float(np.median(residual[keep]))))
            if np.array_equal(new, keep):
                break
            keep = new
        if keep.sum() < min_points or keep.mean() < 0.6:
            return None, int(keep.sum())
        s, _, t, _, R = similarity(p[keep], q[keep])
        return np.column_stack((s * R, t)), int(keep.sum())
    except (ValueError, np.linalg.LinAlgError):
        return None, int(keep.sum())


def inverse_displacement(pos0, displacement, affine):
    position = np.asarray(pos0) + np.asarray(displacement)
    return (position - affine[:, 2]) @ np.linalg.inv(affine[:, :2]).T - pos0


def fit_tracks(tracks, visible, pool, *, min_points=8):
    tracks, visible = np.asarray(tracks, np.float64), np.asarray(visible, bool)
    matrices = np.full((len(tracks), 2, 3), np.nan)
    valid = np.zeros(len(tracks), bool)
    matrices[0] = np.column_stack((np.eye(2), np.zeros(2)))
    valid[0] = True
    for frame in range(1, len(tracks)):
        selected = np.asarray(pool, bool) & visible[0] & visible[frame]
        matrix, _ = fit_similarity(tracks[0, selected], tracks[frame, selected], min_points=min_points)
        if matrix is not None:
            matrices[frame], valid[frame] = matrix, True
    return matrices, valid


def compensate(pos0, displacement, matrices, valid):
    result = np.full_like(displacement, np.nan, dtype=np.float64)
    for frame in np.flatnonzero(valid):
        result[:, frame] = inverse_displacement(pos0, displacement[:, frame], matrices[frame])
    return result


def fit_camera(p0, disp, ok, iters=4, geom=None):
    from .instrument import content_mask
    ok = np.asarray(ok, bool) & content_mask(p0, geom)[:, None]
    count = disp.shape[1]
    out = np.full((count, 4), np.nan)
    out[0] = [1.0, 0.0, 0.0, int(ok[:, 0].sum())]
    rotations, translations = [np.eye(2) for _ in range(count)], [np.zeros(2) for _ in range(count)]
    for frame in range(1, count):
        selected = ok[:, 0] & ok[:, frame]
        affine, inliers = fit_similarity(p0[selected], p0[selected] + disp[selected, frame], iters=iters)
        out[frame, 3] = inliers
        if affine is None:
            continue
        scale = np.sqrt(np.linalg.det(affine[:, :2]))
        rotation, translation = affine[:, :2] / scale, affine[:, 2]
        center_displacement = affine[:, :2] @ CENTER + translation - CENTER
        out[frame] = [scale, np.degrees(np.arctan2(rotation[1, 0], rotation[0, 0])),
                      np.linalg.norm(center_displacement), inliers]
        rotations[frame], translations[frame] = rotation, translation
    return out, rotations, translations
