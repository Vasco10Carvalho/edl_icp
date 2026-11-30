"""Seq 04 diagnostics: weights, spatial distribution and ICP behaviour of S vs the 6 weighted variants (K/C/P x A/B), no loop closure, instrumented build.
Inputs  : $EDL_WORK/diag04/<cfg>/{logs/tracking_04.csv, dump/04/*.icp, poses/04.txt}; multipliers (.mult); ref increments.
Outputs : experiments/diag_seq04_seq00/seq04/{weights_per_frame.csv, weights_by_class.csv, icp_per_frame.csv, icp_summary.csv, fig_*.png}
Reconstructed ICP weight of a winner pixel: w = huber(|r_est|) * m,  huber = min(1, 0.5/|r|) (factor 0.5 as in the config).  The semantic-consistency factor
C_semantic (only for movable classes in the MODEL) is NOT in the dump and is not included (seq 04: few movable points; same factor in S and in all variants).
Residuals r_est are the point-to-plane residuals at the FINAL increment of each run, so they depend on each run's own convergence."""
import sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.spatial import cKDTree
from scipy.stats import spearmanr
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / "src"))
from edl_icp.semantics import _LUT, CLASS_NAMES      # noqa: E402
import sys as _sys; _sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src")); from edl_icp.paths import KITTI_ROOT, WORK_DIR
D = (WORK_DIR / "diag04"); ML = WORK_DIR; OUT = ROOT / "experiments/diag_seq04_seq00/seq04"; OUT.mkdir(parents=True, exist_ok=True)
DATA = (KITTI_ROOT / "sequences/04")
MULT = {"KA": ML / "mult/A", "KB": ML / "mult/B", "CA": ML / "mult_cal/A", "CB": ML / "mult_cal/B", "PA": ML / "mult_p4s/A", "PB": ML / "mult_p4s/B"}
CFGS = ["S", "KA", "KB", "CA", "CB", "PA", "PB"]
REC = np.dtype([("xyz", "<f4", 3), ("rr", "<f4"), ("dr", "<f4"), ("cr", "<f4"), ("re", "<f4"), ("de", "<f4"), ("ce", "<f4"), ("flags", "u1"), ("label", "u1"), ("pad", "<u2")])
REF = np.fromfile(ML / "ref_incr/04.f64").reshape(-1, 4, 4)
FACTOR = 0.5

def frames(cfg):
    return sorted((D / cfg / "dump/04").glob("*.icp"))

# ---------------- weights
rows, cls_mass, samples = [], {}, {}
for cfg in CFGS:
    cm = np.zeros(20); cm_n = np.zeros(20)
    for f in frames(cfg):
        k = int(f.stem); a = np.fromfile(f, dtype=REC); a = a[(a["flags"] & 8) > 0]       # inliers at the estimated increment
        if len(a) < 100: continue
        scan = np.fromfile(DATA / "velodyne" / f"{k:06d}.bin", dtype=np.float32).reshape(-1, 4)[:, :3]
        tree = cKDTree(scan); dist, idx = tree.query(a["xyz"], workers=4); assert (dist < 1e-4).mean() > 0.99
        a, idx = a[dist < 1e-4], idx[dist < 1e-4]
        m = np.ones(len(a), np.float32) if cfg == "S" else np.fromfile(MULT[cfg] / "04" / f"{k:06d}.mult", dtype=np.float32)[idx]
        h = np.minimum(1.0, FACTOR / np.maximum(np.abs(a["re"]), 1e-9)); w = h * m; cl = _LUT[a["label"].astype(np.uint16)]
        rng = np.linalg.norm(a["xyz"], axis=1)
        # APPROXIMATE data-point normals (PCA of the 20 nearest raw points; the ICP uses the surfel-model normals, not available in the dump) -> where does the weight constrain the translation?
        _, nb = tree.query(a["xyz"], k=20, workers=4); Q = scan[nb].astype(np.float64); Q -= Q.mean(1, keepdims=True)
        nrm = np.linalg.eigh(np.einsum("nki,nkj->nij", Q, Q))[1][:, :, 0]
        Cw = np.einsum("n,ni,nj->ij", w, nrm, nrm) / w.sum(); ev = np.linalg.eigvalsh(Cw); fx = Cw[0, 0]
        ess = w.sum() ** 2 / (w ** 2).sum(); ess_h = h.sum() ** 2 / (h ** 2).sum()
        ws = np.sort(w)[::-1]; top10 = ws[: max(1, len(ws) // 10)].sum() / ws.sum()
        rho = spearmanr(m, np.abs(a["rr"])).correlation if cfg != "S" else np.nan
        lo, hi = m < 0.5, m > 1.5
        rows.append(dict(cfg=cfg, frame=k, n=len(a), m_mean=m.mean(), m_std=m.std(), m_p05=np.percentile(m, 5), m_p50=np.median(m), m_p95=np.percentile(m, 95),
                         frac_m_lt_0_5=lo.mean(), frac_m_gt_1_5=hi.mean(), w_mean=w.mean(), ess_frac=ess / len(w), ess_frac_huber_only=ess_h / len(w),
                         ess_ratio=ess / ess_h, top10_mass=top10, spearman_m_absrr=rho,
                         absrr_m_lt_0_5=np.abs(a["rr"])[lo].mean() if lo.any() else np.nan, absrr_m_gt_1_5=np.abs(a["rr"])[hi].mean() if hi.any() else np.nan,
                         absrr_all=np.abs(a["rr"]).mean(), w_weighted_absre=(w * np.abs(a["re"])).sum() / w.sum(), mean_range=rng.mean(), w_range_corr=spearmanr(rng, w).correlation, info_fx=fx, info_lmin=ev[0], info_lmax=ev[2], info_ratio=ev[0] / ev[2], w_mass_range_gt30=w[rng > 30].sum() / w.sum(), pts_range_gt30=(rng > 30).mean()))
        for c in range(20): cm[c] += w[cl == c].sum(); cm_n[c] += (cl == c).sum()
        if k % 10 == 0: samples.setdefault(cfg, []).append((k, a["xyz"].copy(), m.copy(), cl.copy(), rng.copy(), np.abs(a["rr"]).copy()))
    cls_mass[cfg] = (cm / cm.sum(), cm_n / cm_n.sum())
import csv
keys = list(rows[0]); 
with open(OUT / "weights_per_frame.csv", "w", newline="") as f:
    wr = csv.DictWriter(f, keys); wr.writeheader(); wr.writerows(rows)
with open(OUT / "weights_by_class.csv", "w") as f:
    f.write("class," + ",".join(f"{c}_weight_mass,{c}_point_share" for c in CFGS) + "\n")
    for c in range(20): f.write(CLASS_NAMES[c] + "," + ",".join(f"{cls_mass[g][0][c]:.5f},{cls_mass[g][1][c]:.5f}" for g in CFGS) + "\n")
def agg(cfg, key): return np.nanmean([r[key] for r in rows if r["cfg"] == cfg])
print("cfg | m mean/std | p05 p50 p95 | m<0.5 | m>1.5 | ESS% | ESS%(huber only) | ESS ratio | top10% mass | spearman(m,|rr_GT|) | |rr| (m<.5) vs (m>1.5) vs all")
for cfg in CFGS:
    print(cfg, " | ".join("%.3f" % agg(cfg, k) for k in ["m_mean", "m_std", "m_p05", "m_p50", "m_p95", "frac_m_lt_0_5", "frac_m_gt_1_5", "ess_frac", "ess_frac_huber_only", "ess_ratio", "top10_mass", "spearman_m_absrr", "absrr_m_lt_0_5", "absrr_m_gt_1_5", "absrr_all", "w_range_corr", "info_fx", "info_lmin", "info_ratio", "w_mass_range_gt30", "pts_range_gt30"]))

# ---------------- ICP behaviour
def incs(cfg):
    a = np.genfromtxt(D / cfg / "logs/tracking_04.csv", delimiter=",", names=True)
    T = np.stack([a[f"final_increment_{r}{c}"] for r in range(3) for c in range(4)], 1).reshape(-1, 3, 4)
    return a, T
icp = {}
for cfg in CFGS:
    a, T = incs(cfg); n = len(a)
    tr = np.zeros(n); rot = np.zeros(n); fwd = np.zeros(n); spd = np.zeros(n)
    for i in range(1, n):
        M = np.vstack([T[i], [0, 0, 0, 1]]); E = np.linalg.inv(REF[i]) @ M
        tr[i] = np.linalg.norm(E[:3, 3]); rot[i] = np.degrees(np.arccos(np.clip((np.trace(E[:3, :3]) - 1) / 2, -1, 1)))
        u = REF[i][:3, 3] / np.linalg.norm(REF[i][:3, 3]); fwd[i] = (M[:3, 3] - REF[i][:3, 3]) @ u; spd[i] = np.linalg.norm(M[:3, 3]) / np.linalg.norm(REF[i][:3, 3])
    icp[cfg] = dict(a=a, tr=tr, rot=rot, fwd=fwd, spd=spd)
with open(OUT / "icp_per_frame.csv", "w") as f:
    f.write("cfg,frame,iterations,success,valid,inlier,outlier,invalid,outlier_ratio,residual,inlier_residual,t_err_incr,r_err_incr,fallback,err_t_vs_GT_m,err_r_vs_GT_deg,fwd_err_m,speed_ratio\n")
    for cfg in CFGS:
        d = icp[cfg]; a = d["a"]
        for i in range(len(a)):
            f.write(f"{cfg},{int(a['timestamp'][i])},{int(a['primary_iterations'][i])},{int(a['primary_success'][i])},{int(a['primary_valid'][i])},{int(a['primary_inlier'][i])},{int(a['primary_outlier'][i])},{int(a['primary_invalid'][i])},"
                    f"{a['primary_outlier'][i] / max(a['primary_outlier'][i] + a['primary_inlier'][i], 1):.4f},{a['primary_residual'][i]:.5f},{a['primary_inlier_residual'][i]:.5f},{a['t_err'][i]:.5f},{a['r_err'][i]:.5f},{int(a['fallback_triggered'][i])},"
                    f"{d['tr'][i]:.5f},{d['rot'][i]:.5f},{d['fwd'][i]:.5f},{d['spd'][i]:.5f}\n")
sl = slice(2, None)
summ = []
print("\ncfg | iters mean | frac iters==cap | valid | inlier | outlier ratio | residual | inlier residual | fallback | err_t/frame (mm) | err_r/frame (mdeg) | fwd bias (mm) | speed ratio")
for cfg in CFGS:
    d = icp[cfg]; a = d["a"]; it = a["primary_iterations"][sl]
    r = dict(cfg=cfg, iters=it.mean(), frac_cap=(it >= it.max()).mean(), valid=a["primary_valid"][sl].mean(), inlier=a["primary_inlier"][sl].mean(),
             outlier_ratio=np.mean(a["primary_outlier"][sl] / (a["primary_outlier"][sl] + a["primary_inlier"][sl])), residual=a["primary_residual"][sl].mean(),
             inlier_residual=a["primary_inlier_residual"][sl].mean(), fallback=a["fallback_triggered"][sl].sum(), err_t_mm=1e3 * d["tr"][sl].mean(), err_r_mdeg=1e3 * d["rot"][sl].mean(),
             fwd_bias_mm=1e3 * d["fwd"][sl].mean(), speed_ratio=d["spd"][sl].mean())
    summ.append(r); print(cfg, " | ".join("%.4g" % v for k, v in r.items() if k != "cfg"))
with open(OUT / "icp_summary.csv", "w") as f:
    f.write(",".join(summ[0]) + "\n"); [f.write(",".join(str(v) for v in r.values()) + "\n") for r in summ]

# ---------------- figures
col = {"S": "k", "KA": "tab:blue", "KB": "tab:cyan", "CA": "tab:red", "CB": "tab:orange", "PA": "tab:green", "PB": "tab:olive"}
fig, ax = plt.subplots(2, 3, figsize=(15, 7))
for cfg in CFGS[1:]:
    fr = [r for r in rows if r["cfg"] == cfg]; x = [r["frame"] for r in fr]
    ax[0, 0].plot(x, [r["m_mean"] for r in fr], color=col[cfg], label=cfg); ax[0, 1].plot(x, [r["ess_ratio"] for r in fr], color=col[cfg])
    ax[0, 2].plot(x, [r["spearman_m_absrr"] for r in fr], color=col[cfg]); ax[1, 0].plot(x, [r["frac_m_lt_0_5"] for r in fr], color=col[cfg])
    ax[1, 1].plot(x, [r["top10_mass"] for r in fr], color=col[cfg])
fr = [r for r in rows if r["cfg"] == "S"]; ax[1, 1].plot([r["frame"] for r in fr], [r["top10_mass"] for r in fr], "k--", label="S")
for a_, t in zip(ax.ravel(), ["mean m (inliers)", "ESS ratio (w=h*m) / (w=h)", "Spearman(m, |resid. at GT|)", "fraction m<0.5", "top-10% points' weight mass", ""]): a_.set_title(t); a_.set_xlabel("frame")
ax[0, 0].legend(ncol=3, fontsize=8); ax[1, 1].legend(); ax[1, 2].axis("off"); plt.tight_layout(); plt.savefig(OUT / "fig_weights_vs_frame.png", dpi=110); plt.close()
fig, ax = plt.subplots(1, 2, figsize=(14, 4.5)); order = np.argsort(-cls_mass["S"][1])[:8]
for j, (title, ix) in enumerate([("weight mass share by class (top-8 classes by points)", 0), ("(weight mass share) / (point share)", None)]):
    for q, cfg in enumerate(CFGS):
        v = cls_mass[cfg][0][order] if ix == 0 else cls_mass[cfg][0][order] / np.maximum(cls_mass[cfg][1][order], 1e-9)
        ax[j].bar(np.arange(len(order)) + 0.11 * q - 0.33, v, 0.11, color=col[cfg], label=cfg)
    ax[j].set_xticks(range(len(order))); ax[j].set_xticklabels([CLASS_NAMES[c] for c in order], rotation=30); ax[j].set_title(title)
ax[0].legend(ncol=4, fontsize=8); plt.tight_layout(); plt.savefig(OUT / "fig_weights_by_class.png", dpi=110); plt.close()
fig, ax = plt.subplots(2, 3, figsize=(15, 7), sharex=True, sharey=True)
for a_, cfg in zip(ax.ravel(), CFGS[1:]):
    k, xyz, m, cl, rng, rr = [s for s in samples[cfg] if s[0] == 130][0]
    h = a_.hexbin(rng, m, gridsize=40, bins="log", mincnt=1, extent=(0, 60, 0.2, 1.8)); a_.set_title(f"{cfg}: m vs range (frame 130)"); a_.set_xlabel("range (m)")
plt.tight_layout(); plt.savefig(OUT / "fig_m_vs_range.png", dpi=110); plt.close()
for kf in (50, 130, 220):
    fig, ax = plt.subplots(2, 3, figsize=(17, 8), sharex=True, sharey=True)
    for a_, cfg in zip(ax.ravel(), CFGS[1:]):
        k, xyz, m, cl, rng, rr = [s for s in samples[cfg] if s[0] == kf][0]
        sc = a_.scatter(xyz[:, 1], xyz[:, 0], c=m, s=1.5, cmap="RdBu_r", vmin=0.25, vmax=1.75); a_.set_title(f"{cfg} frame {kf}: m (BEV, x forward)"); a_.set_aspect("equal"); a_.set_xlim(-25, 25); a_.set_ylim(-5, 50)
    fig.colorbar(sc, ax=ax.ravel().tolist(), shrink=0.7, label="m"); plt.savefig(OUT / f"fig_spatial_m_frame{kf}.png", dpi=100); plt.close()
fig, ax = plt.subplots(2, 3, figsize=(15, 7))
for cfg in CFGS:
    d = icp[cfg]; x = np.arange(len(d["tr"])); ax[0, 0].plot(x, np.cumsum(d["fwd"]), color=col[cfg], label=cfg); ax[0, 1].plot(x, d["tr"] * 1e3, color=col[cfg], lw=0.7)
    ax[0, 2].plot(x, d["rot"] * 1e3, color=col[cfg], lw=0.7); ax[1, 0].plot(x, d["a"]["primary_iterations"], color=col[cfg], lw=0.7)
    ax[1, 1].plot(x, d["a"]["primary_inlier"], color=col[cfg], lw=0.7); ax[1, 2].plot(x, d["a"]["primary_inlier_residual"], color=col[cfg], lw=0.7)
for a_, t in zip(ax.ravel(), ["cumulative forward error vs GT (m)", "per-frame translation error vs GT (mm)", "per-frame rotation error vs GT (mdeg)", "ICP iterations", "inliers", "inlier residual"]): a_.set_title(t); a_.set_xlabel("frame")
ax[0, 0].legend(ncol=4, fontsize=8); plt.tight_layout(); plt.savefig(OUT / "fig_icp_behaviour.png", dpi=110); plt.close()
print("done")
