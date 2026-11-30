"""Per-point input features (scan + predicted semantics only; NO ground truth, NO map, NO residual)
and GT-dependent reference labels (kept strictly separate)."""
import numpy as np
from scipy.spatial import cKDTree

FEATURE_NAMES = ["range", "cos_incidence", "curvature", "planarity", "density_r", "knn_dist"]


def _pca(nb):
    """nb: (M,K,3) -> centroid (M,3), eigenvalues ascending (M,3), eigenvectors (M,3,3) [cols]."""
    c = nb.mean(axis=1)
    d = nb - c[:, None, :]
    cov = np.einsum("mki,mkj->mij", d, d) / max(nb.shape[1] - 1, 1)
    w, v = np.linalg.eigh(cov)
    return c, np.clip(w, 0.0, None), v


def point_features(scan, query, tree=None, k=20, radius=0.5, workers=-1):
    """Geometric features of `query` points using neighbourhoods in the FULL scan.

    scan: (N,3) full preprocessed scan (sensor frame); query: (M,3) points (subset of scan).
    Returns (M, 6) float32 following FEATURE_NAMES.
    """
    tree = tree or cKDTree(scan)
    dist, idx = tree.query(query, k=k, workers=workers)
    nb = scan[idx]                                   # (M,k,3)
    _, w, v = _pca(nb)
    n = v[:, :, 0]                                   # normal = smallest-eigenvalue direction
    rng = np.linalg.norm(query, axis=1)
    cos_inc = np.abs(np.einsum("mi,mi->m", n, query)) / np.maximum(rng, 1e-9)
    s = np.maximum(w.sum(axis=1), 1e-12)
    curvature = w[:, 0] / s                          # surface variation
    planarity = (w[:, 1] - w[:, 0]) / np.maximum(w[:, 2], 1e-12)
    density = tree.query_ball_point(query, r=radius, workers=workers, return_length=True)
    return np.stack([rng, cos_inc, curvature, planarity, density, dist[:, -1]], axis=1).astype(np.float32)


def plane_labels(points, map_tree, map_pts, k=12, radius=1.0, min_nb=5, workers=-1):
    """GT-dependent labels. `points`: (M,3) already expressed in the MAP frame at the reference pose.

    Plane = PCA fit of the k nearest map points within `radius`. Returns dict of float32 arrays:
      d_plane  |n.(p-c)|  (reference geometric error, m)
      p2p      distance to the nearest map point (m)
      curv     lambda0/sum(lambda) of the fitted patch (non-planar zones -> large)
      planar   (l1-l0)/l2 of the fitted patch
      rms      sqrt(lambda0): plane-fit RMS of the map patch (m)
      n_nb     number of neighbours used
      valid    bool, n_nb >= min_nb
    """
    M = len(points)
    dist, idx = map_tree.query(points, k=k, distance_upper_bound=radius, workers=workers)
    ok = np.isfinite(dist)                           # (M,k)
    n_nb = ok.sum(axis=1)
    idx2 = np.where(ok, idx, 0)
    nb = map_pts[idx2]                               # (M,k,3)
    # masked PCA (pad with the centroid of valid points so padded rows contribute nothing)
    wgt = ok[:, :, None].astype(np.float64)
    cnt = np.maximum(wgt.sum(axis=1), 1.0)
    c = (nb * wgt).sum(axis=1) / cnt
    d = (nb - c[:, None, :]) * wgt
    cov = np.einsum("mki,mkj->mij", d, d) / np.maximum(cnt - 1.0, 1.0)[:, :, None]
    cov = np.where((n_nb >= min_nb)[:, None, None], cov, np.eye(3))
    w, v = np.linalg.eigh(cov)
    w = np.clip(w, 0.0, None)
    n = v[:, :, 0]
    d_plane = np.abs(np.einsum("mi,mi->m", n, points - c))
    s = np.maximum(w.sum(axis=1), 1e-12)
    out = dict(d_plane=d_plane, p2p=np.where(ok[:, 0], dist[:, 0], np.inf), curv=w[:, 0] / s,
               planar=(w[:, 1] - w[:, 0]) / np.maximum(w[:, 2], 1e-12), rms=np.sqrt(w[:, 0]))
    valid = n_nb >= min_nb
    out = {kk: np.where(valid, vv, np.nan).astype(np.float32) for kk, vv in out.items()}
    out["p2p"] = np.where(np.isfinite(dist[:, 0]), dist[:, 0], np.nan).astype(np.float32)
    out["n_nb"] = n_nb.astype(np.uint8)
    out["valid"] = valid
    return out
