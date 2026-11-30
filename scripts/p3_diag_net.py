"""Phase 3 diagnostics on the UNSEEN sequences (each one scored with the model of the fold that excludes it).

(1) effective yaw lever arm L = sqrt(I_zz / sum w) of the last-ICP-iteration correspondences, with w = GM weight x multiplier, as a
    ratio to the baseline (m = 1); mean over frames   [mechanism check from Phase 2]
(2) network-level: Spearman(R, e), Spearman(vacuity, e), Spearman(1 - c_density, e) with e = |plane distance| (labels used ONLY for scoring),
    nll/accuracy over the bins, vacuity / density summary.
Writes docs/reports/fase3_diag_net.json.
"""
import json, sys, datetime
from pathlib import Path
import numpy as np, torch, yaml
from scipy.stats import spearmanr
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
from edl_icp.model_io import PointNet, raw_to_input, Density, multiplier
from edl_icp.kabsch import gm_weights
from edl_icp.sampling import RANGE_EDGES
from edl_icp.weighting import LAMBDA_V2

cfg = yaml.safe_load(open(ROOT / "configs/phase3.yaml")); edges = np.array(cfg["bins_edges_m"])
D = sys.argv[1] if len(sys.argv) > 1 else f"{datetime.date.today():%Y-%m-%d}"
fold_of = {s: f for f, ss in cfg["folds"].items() for s in ss}
lut = np.array([LAMBDA_V2[c] for c in range(20)])
rng_ = np.random.RandomState(0)


def load_model(path):
    c = torch.load(path, weights_only=False); net = PointNet(c["kind"]); net.load_state_dict(c["state"]); net.eval()
    return c, net, (Density(**c["density"]) if c["density"] is not None else None)


def apply(c, net, dens, feat, cls):
    X = torch.from_numpy(raw_to_input(feat, cls, c["stats"])); ck = torch.tensor(c["ck"], dtype=torch.float32)
    with torch.no_grad():
        z, h = net(X, with_latent=True)
        m, aux = multiplier(net, z, h, ck, c["R_ref"], tuple(c["clip"]), density=dens, mode=c["mode"])
        p, al = net.probs_alpha(z)
    return m.double().numpy(), p.numpy(), (al.sum(-1).numpy() if al is not None else None), (dens(h).numpy() if dens is not None else None), (p @ ck ** 2).numpy()


out = {}
for s in [f"{i:02d}" for i in range(11)]:
    f = fold_of[s]; cA, nA, dA = load_model(ROOT / f"experiments/{D}_p3_{f}_A/model.pt"); cB, nB, dB = load_model(ROOT / f"experiments/{D}_p3_{f}_B/model.pt")
    rm = np.array(cB["extra"]["range_means"])
    L = {k: [] for k in ["1", "L", "A", "B", "Brn"]}; W = {k: [] for k in L}
    e_all, RA, RB, uB, cdB, yy, accA, accB = [], [], [], [], [], [], [], []
    nllA = nllB = 0.0; npts = 0
    for pf in sorted((ROOT / "data" / f"phase1_kiss_seq{s}").glob("part_*.npz")):
        z = np.load(pf); sizes = z["sizes"]; off = np.r_[0, np.cumsum(sizes)]
        feat, cls, xyz, tgt, dpl, val = z["feat"], z["cls"], z["xyz"], z["tgt"], z["d_plane"], z["valid"]
        mA, pA, _, _, rA = apply(cA, nA, dA, feat, cls); mB, pB, SB, cdb, rB = apply(cB, nB, dB, feat, cls)
        rb = np.clip(np.searchsorted(RANGE_EDGES, feat[:, 0], side="right") - 1, 0, 4); mBrn = mB / rm[rb]; mL = lut[cls]
        ok = val & np.isfinite(dpl)
        if ok.any():
            e = dpl[ok].astype(np.float64); y = np.digitize(e, edges); n_ = len(e)
            nllA += -np.log(pA[ok][np.arange(n_), y] + 1e-9).sum(); nllB += -np.log(pB[ok][np.arange(n_), y] + 1e-9).sum(); npts += n_
            accA.append((pA[ok].argmax(1) == y)); accB.append((pB[ok].argmax(1) == y))
            sel = rng_.rand(n_) < 0.15      # subsample for the rank correlations
            e_all.append(e[sel]); RA.append(rA[ok][sel]); RB.append(rB[ok][sel]); uB.append(5.0 / SB[ok][sel]); cdB.append(cdb[ok][sel])
        for j in range(len(sizes)):
            sl = slice(off[j], off[j + 1]); x = xyz[sl].astype(np.float64); tg = tgt[sl, 2].astype(np.float64)
            v = np.isfinite(tg).all(1)
            if v.sum() < 10: continue
            Ts = z["T_iter"][j, 2]; sT = x @ Ts[:3, :3].T + Ts[:3, 3]
            w0 = gm_weights(torch.from_numpy(sT[v]), torch.from_numpy(tg[v]), float(z["sigma"][j])).numpy(); xv = x[v]
            for k, mm in [("1", None), ("L", mL), ("A", mA), ("B", mB), ("Brn", mBrn)]:
                w = w0 if mm is None else w0 * mm[sl][v]; sw = w.sum(); c = (w[:, None] * xv).sum(0) / sw; r = xv - c
                L[k].append(np.sqrt((w * (r[:, 0] ** 2 + r[:, 1] ** 2)).sum() / sw)); W[k].append(sw)
    b = np.array(L["1"]); res = {}
    for k in ["L", "A", "B", "Brn"]:
        a = np.array(L[k]); res[k] = dict(lever_ratio=float(np.mean(a / b)), weight_ratio=float(np.mean(np.array(W[k]) / np.array(W["1"]))))
    e = np.concatenate(e_all); sp = lambda x: float(spearmanr(x, e).correlation)
    res["net"] = dict(fold=f, n_points=int(npts), nll_A=nllA / npts, nll_B=nllB / npts, acc_A=float(np.concatenate(accA).mean()), acc_B=float(np.concatenate(accB).mean()),
                      spearman_R_A=sp(np.concatenate(RA)), spearman_R_B=sp(np.concatenate(RB)), spearman_vacuity_B=sp(np.concatenate(uB)),
                      spearman_lowdensity_B=sp(1 - np.concatenate(cdB)), vacuity_mean=float(np.concatenate(uB).mean()), vacuity_std=float(np.concatenate(uB).std()),
                      c_density_mean=float(np.concatenate(cdB).mean()), c_density_p5=float(np.percentile(np.concatenate(cdB), 5)), mean_e_cm=float(e.mean() * 100))
    out[s] = res
    print(s, f, {k: round(res[k]["lever_ratio"], 3) for k in ["L", "A", "B", "Brn"]}, {k: round(v, 3) for k, v in res["net"].items() if k.startswith("spearman")}, flush=True)
(ROOT / "docs/reports/fase3_diag_net.json").write_text(json.dumps(out, indent=1, default=float))
