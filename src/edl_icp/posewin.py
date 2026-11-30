"""Windowed pose loss for fine-tuning the per-point network (KISS-ICP).

For frame k the stored LAST-iteration correspondences (sT_i = T_start s_i -> tgt_i) are fixed. With weights
w_i = GM_i * m_i the weighted Kabsch solution gives T*_k(w) = dT_k T_start_k. The per-frame increment is
Delta_k(w) = inv(P_{k-1}) T*_k(w), with P_{k-1} the (frozen) baseline pose. A window chains K increments,
C = Delta_{a+1} ... Delta_{a+K}, and is compared with the GT relative pose inv(G_a) G_{a+K}.
GT is used for the training/validation target ONLY.
"""
import numpy as np, torch
from pathlib import Path
from .kabsch import weighted_kabsch, gm_weights
from .model_io import raw_to_input, multiplier

DATA = Path("/home/antonio/workspace/partilha_remota/datasets/kitti_odometry/dataset")


def gt_lidar(seq="00"):
    calib = {l.split(":")[0]: np.array(l.split(":")[1].split(), float) for l in open(DATA / "sequences" / seq / "calib.txt") if ":" in l}
    Tr = np.eye(4); Tr[:3, :4] = calib["Tr"].reshape(3, 4)
    a = np.loadtxt(DATA / "poses" / f"{seq}.txt").reshape(-1, 12)
    Gc = np.tile(np.eye(4), (len(a), 1, 1)); Gc[:, :3, :] = a.reshape(-1, 3, 4)
    return np.linalg.inv(Tr) @ Gc @ Tr


class FrameStore:
    """Per-frame views of a split loaded with dataset.load_split (keys: frame, xyz, feat, cls, tgt)."""
    def __init__(self, d, stats):
        F = d["_frames"]; ids = F["frame_id"]
        self.ids = ids; self.pos = {int(f): j for j, f in enumerate(ids)}
        off = np.searchsorted(d["frame"], ids); self.off = np.r_[off, len(d["frame"])]
        Ts = F["T_iter"][:, 2]                                   # pose at the start of the last saved iteration
        self.Tstart = Ts; self.Test = F["T_est"]; self.sigma = F["sigma"]
        xyz = d["xyz"].astype(np.float64); tgt = d["tgt"][:, 2].astype(np.float64)
        sT = np.empty_like(xyz)
        for j in range(len(ids)):
            s = slice(self.off[j], self.off[j + 1]); sT[s] = xyz[s] @ Ts[j][:3, :3].T + Ts[j][:3, 3]
        self.sT, self.tgt = torch.from_numpy(sT), torch.from_numpy(tgt)
        self.X = torch.from_numpy(raw_to_input(d["feat"], d["cls"], stats))
        self.valid = torch.isfinite(self.tgt).all(1)

    def has_window(self, a, K):
        return all((a + i) in self.pos for i in range(0, K + 1))

    def window_starts(self, K, stride=1):
        return [a for a in sorted(self.pos) if a >= 1 and a % stride == 0 and self.has_window(a, K)]

    def P(self, k):                                              # baseline pose of frame k (identity for frame 0)
        return self.Test[self.pos[k]] if k in self.pos else np.eye(4)


def _ang(R):
    return torch.acos(((torch.trace(R) - 1) / 2).clamp(-1 + 1e-9, 1 - 1e-9))


def baseline_window_error(store, G, starts, K):
    """(|dt| [m], |dtheta| [rad]) of the chained BASELINE solution vs GT for each window (the sigma_t^K / sigma_r^K method)."""
    out = []
    for a in starts:
        C = np.linalg.inv(store.P(a)) @ store.P(a + K); gtrel = np.linalg.inv(G[a]) @ G[a + K]
        dT = np.linalg.inv(gtrel) @ C
        out.append((np.linalg.norm(dT[:3, 3]), np.arccos(np.clip((np.trace(dT[:3, :3]) - 1) / 2, -1, 1))))
    return np.array(out)


def huber(x, delta):
    ax = (x * x + 1e-12).sqrt()
    return torch.where(ax <= delta, 0.5 * ax ** 2, delta * (ax - 0.5 * delta))


def window_losses(store, G, starts, K, net, ck, R_ref, clip, density, mode, sig_t, sig_r, delta=1.5, ste=True, use_model=True):
    """Returns (mean loss, per-window (|dt|, |dtheta|) tensor, number of degenerate-skipped windows)."""
    frames = [a + i for a in starts for i in range(1, K + 1)]
    idx = [store.pos[k] for k in frames]
    sl = [slice(store.off[j], store.off[j + 1]) for j in idx]
    if use_model:
        X = torch.cat([store.X[s] for s in sl])
        z, h = net(X, with_latent=True)
        m, _ = multiplier(net, z, h, ck, R_ref, clip, density=density, mode=mode, ste=ste)
        cuts = np.cumsum([0] + [s.stop - s.start for s in sl])
    losses, errs, skipped = [], [], 0
    for wi, a in enumerate(starts):
        C = torch.eye(4, dtype=torch.float64); bad = False
        for i in range(K):
            f = wi * K + i; j = idx[f]; s = sl[f]
            v = store.valid[s]; sT, tg = store.sT[s][v], store.tgt[s][v]
            w = gm_weights(sT, tg, float(store.sigma[j]))
            if use_model:
                w = w * m[cuts[f]:cuts[f + 1]][v].double()
            dT, fl = weighted_kabsch(sT, tg, w)
            if bool(fl["few"] | fl["rank"] | fl["gap"]):
                bad = True; break
            Tstar = dT @ torch.from_numpy(store.Tstart[j])
            C = C @ (torch.from_numpy(np.linalg.inv(store.P(a + i))) @ Tstar)
        if bad:
            skipped += 1; continue
        gtrel = torch.from_numpy(np.linalg.inv(G[a]) @ G[a + K])
        dT = torch.linalg.inv(gtrel) @ C
        dt = (dT[:3, 3].pow(2).sum() + 1e-18).sqrt(); dth = _ang(dT[:3, :3])
        errs.append(torch.stack([dt, dth]))
        losses.append(huber(dt / sig_t, delta) + huber(dth / sig_r, delta))
    if not losses:
        return None, torch.zeros(0, 2), skipped
    return torch.stack(losses).mean(), torch.stack(errs), skipped
