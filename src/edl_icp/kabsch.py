"""Differentiable weighted rigid alignment (Kabsch/Umeyama, no scale) for the KISS-ICP pose loss.

Given fixed correspondences (src_i -> tgt_i) and weights w_i >= 0, returns the SE(3) T* minimising
sum_i w_i ||R src_i + t - tgt_i||^2, in closed form via SVD. Degenerate cases are *flagged*, never silently
differentiated through: the caller must mask flagged frames out of the loss.
  - too few / too little total weight           -> flag `few`
  - rank(H) < 2 (all points collinear)          -> flag `rank`   (rotation under-determined)
  - near-repeated singular values (planar scenes: s2 ~ s3, or s1 ~ s2) -> flag `gap` (SVD gradient blows up)
  - det(U V^T) < 0 reflection                   -> fixed by the standard diag(1,1,det) correction
Everything runs in float64.
"""
import torch

EPS_W, MIN_PTS, RANK_RATIO, GAP_RATIO = 1e-9, 10, 1e-8, 1e-6


def weighted_kabsch(src, tgt, w):
    """src, tgt: (N,3); w: (N,) -> (T (4,4), flags dict of 0-d bool tensors). float64 internally."""
    src, tgt, w = src.double(), tgt.double(), w.double()
    sw = w.sum()
    few = (w > 0).sum() < MIN_PTS or sw < EPS_W
    if few:
        return torch.eye(4, dtype=torch.float64), dict(few=torch.tensor(True), rank=torch.tensor(False), gap=torch.tensor(False))
    ws = w / sw
    cs, ct = (ws[:, None] * src).sum(0), (ws[:, None] * tgt).sum(0)
    H = ((src - cs) * ws[:, None]).T @ (tgt - ct)                    # (3,3): sum w (s-cs)(t-ct)^T
    U, S, Vh = torch.linalg.svd(H)
    rank_bad = S[1] < RANK_RATIO * S[0]
    gap_bad = (S[0] - S[1]) < GAP_RATIO * S[0] or (S[1] - S[2]) < GAP_RATIO * S[0]
    d = torch.sign(torch.det(Vh.T @ U.T))
    D = torch.diag(torch.stack([torch.ones((), dtype=torch.float64), torch.ones((), dtype=torch.float64), d]))
    R = Vh.T @ D @ U.T
    t = ct - R @ cs
    T = torch.eye(4, dtype=torch.float64)
    T = torch.cat([torch.cat([R, t[:, None]], 1), T[3:]], 0)
    return T, dict(few=torch.tensor(False), rank=rank_bad, gap=torch.as_tensor(gap_bad))


def gm_weights(src_T, tgt, sigma):
    """KISS-ICP Geman-McClure weight: sigma^2 / (sigma + ||r||^2)^2 with r = T src - tgt."""
    r2 = ((src_T - tgt) ** 2).sum(-1)
    return sigma ** 2 / (sigma + r2) ** 2


def pose_error(T, T_ref, sigma_t=0.023, sigma_r=1.2e-3):
    """Scale-normalised pose error: |dt|/sigma_t and |rotvec|/sigma_r (noise floors measured in Phase 1)."""
    dT = torch.linalg.inv(T_ref) @ T
    dt = dT[:3, 3].norm()
    c = ((torch.trace(dT[:3, :3]) - 1) / 2).clamp(-1 + 1e-12, 1 - 1e-12)
    return dt / sigma_t, torch.acos(c) / sigma_r
