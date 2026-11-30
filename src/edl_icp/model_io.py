"""Per-point network (MLP), EDL heads, multipliers and checkpoint I/O.

Inputs  : 6 geometric features (features.FEATURE_NAMES) + one-hot predicted class (20)  -> 26 dims. No GT, no residual.
Outputs : 5 logits over error bins.  kind='softmax' (control A) or 'edl' (B, C): evidence = softplus(z), alpha = e + 1.
Multiplier: R = sum_k pbar_k c_k^2 ; m_alea = clip(R_ref/(R+eps), lo, hi) ; m = 1 + c_epi (m_alea - 1)
            c_epi = (1 - B/S) * c_density   (EDL)   |   c_epi = 1 (softmax control A, and table control T)
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from .features import point_features

N_BINS, N_CLASSES, N_FEAT = 5, 20, 6
HID, LAT = 128, 64


def raw_to_input(feat, cls, stats=None):
    """feat (M,6) float32 [range, cos_inc, curvature, planarity, density, knn_dist], cls (M,) -> (M,26) float32."""
    f = np.stack([feat[:, 0] / 50.0, feat[:, 1], np.log10(feat[:, 2] + 1e-4), feat[:, 3],
                  np.log1p(feat[:, 4]), np.log(feat[:, 5] + 1e-3)], axis=1).astype(np.float32)
    if stats is not None:
        f = (f - stats["mean"]) / stats["std"]
    oh = np.zeros((len(cls), N_CLASSES), np.float32); oh[np.arange(len(cls)), cls.astype(int)] = 1.0
    return np.concatenate([f, oh], axis=1)


class PointNet(nn.Module):
    def __init__(self, kind="edl"):
        super().__init__()
        self.kind = kind
        self.body = nn.Sequential(nn.Linear(N_FEAT + N_CLASSES, HID), nn.ReLU(), nn.Linear(HID, HID), nn.ReLU(),
                                  nn.Linear(HID, LAT), nn.ReLU())
        self.head = nn.Linear(LAT, N_BINS)

    def forward(self, x, with_latent=False):
        h = self.body(x)
        z = self.head(h)
        return (z, h) if with_latent else z

    def probs_alpha(self, z):
        """-> pbar (M,5), alpha (M,5) (alpha = None for softmax)."""
        if self.kind == "softmax":
            return F.softmax(z, -1), None
        alpha = F.softplus(z) + 1.0
        return alpha / alpha.sum(-1, keepdim=True), alpha


def ste_clip(x, lo, hi, leak=0.05):
    """Forward: exact clip. Backward: slope 1 inside, `leak` outside (so saturated points still get a gradient)."""
    xc = x.clamp(lo, hi)
    out = (x < lo) | (x > hi)
    return xc + leak * (x - x.detach()) * out.float()


def multiplier(net, z, h, ck, R_ref, clip=(0.25, 1.75), eps=1e-6, density=None, mode="full", ste=False):
    """m_evidential per point. `density`: callable h -> c_density in [0,1] (None -> 1). mode: full|risk_only|vac|dens."""
    pbar, alpha = net.probs_alpha(z)
    R = pbar @ (ck ** 2)
    x = R_ref / (R + eps)
    m_alea = ste_clip(x, *clip) if ste else x.clamp(*clip)
    if net.kind == "softmax" or mode == "risk_only":
        return m_alea, dict(R=R, c_epi=torch.ones_like(R))
    S = alpha.sum(-1)
    c_vac = 1.0 - N_BINS / S
    c_den = density(h) if (density is not None and mode in ("full", "dens")) else torch.ones_like(S)
    c_epi = (c_vac if mode in ("full", "vac") else torch.ones_like(S)) * c_den
    return 1.0 + c_epi * (m_alea - 1.0), dict(R=R, c_epi=c_epi, S=S, c_vac=c_vac, c_den=c_den)


class Density:
    """Mahalanobis density in the latent space (EVORA-style): c = exp(-max(0, m - d95)/d95), m = sqrt((h-mu)^T S^-1 (h-mu)),
    d95 = 95th percentile of m on the training set (in-distribution points keep c ~ 1)."""
    def __init__(self, mu, P, d95):
        self.mu, self.P, self.d95 = mu, P, d95

    @staticmethod
    def fit(h):
        h = h.double()
        mu = h.mean(0); d = h - mu
        cov = d.T @ d / (len(h) - 1) + 1e-3 * torch.eye(h.shape[1], dtype=torch.float64)
        P = torch.linalg.inv(cov)
        m = torch.sqrt(((d @ P) * d).sum(-1).clamp_min(0))
        return Density(mu.float(), P.float(), float(torch.quantile(m[torch.randperm(len(m))[:1_000_000]], 0.95)))

    def maha(self, h):
        d = h - self.mu
        return torch.sqrt(((d @ self.P) * d).sum(-1).clamp_min(0))

    def __call__(self, h):
        return torch.exp(-(self.maha(h) - self.d95).clamp_min(0) / self.d95)

    def state(self):
        return dict(mu=self.mu, P=self.P, d95=self.d95)


def save_checkpoint(path, net, stats, ck, R_ref, density, clip=(0.25, 1.75), mode="full", extra=None):
    torch.save(dict(kind=net.kind, state=net.state_dict(), stats=stats, ck=list(map(float, ck)), R_ref=float(R_ref),
                    density=density.state() if density is not None else None, clip=clip, mode=mode, extra=extra or {}), path)


class ModelWeights:
    """Weight function used inside the odometry runner (inference: once per scan, before the ICP)."""
    needs_features = True

    def __init__(self, ck_data, feat_k=20, feat_radius=0.5, range_neutral=False):
        torch.set_num_threads(4)
        self.rn = None
        if range_neutral:                      # B-rn: divide m by its mean in the point's range bin (measured on the fold's train points)
            self.rn = np.asarray(ck_data["extra"]["range_means"], dtype=np.float64)
        self.net = PointNet(ck_data["kind"]); self.net.load_state_dict(ck_data["state"]); self.net.eval()
        self.stats, self.ck = ck_data["stats"], torch.tensor(ck_data["ck"], dtype=torch.float32)
        self.R_ref, self.clip, self.mode = ck_data["R_ref"], tuple(ck_data["clip"]), ck_data["mode"]
        d = ck_data["density"]
        self.density = Density(d["mu"], d["P"], d["d95"]) if d is not None else None
        self.k, self.r = feat_k, feat_radius

    @classmethod
    def load(cls, path, range_neutral=False):
        return cls(torch.load(path, weights_only=False), range_neutral=range_neutral)

    def __call__(self, pre, source, cls_src, tree):
        feat = point_features(pre, source, tree, k=self.k, radius=self.r)
        x = torch.from_numpy(raw_to_input(feat, cls_src, self.stats))
        with torch.no_grad():
            z, h = self.net(x, with_latent=True)
            m, _ = multiplier(self.net, z, h, self.ck, self.R_ref, self.clip, density=self.density, mode=self.mode)
        m = m.double().numpy()
        if self.rn is not None:
            from .sampling import RANGE_EDGES
            rb = np.clip(np.searchsorted(RANGE_EDGES, feat[:, 0], side="right") - 1, 0, 4)
            m = m / self.rn[rb]
        return m
