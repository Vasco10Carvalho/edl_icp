"""Phase 1 analysis on the TRAIN block of seq 00: error distributions vs noise, bin proposal, c_k, R_ref.
Prints only summaries; writes figures to docs/reports/fase1_figs and stats to docs/reports/fase1_stats.json."""
import json, sys
from pathlib import Path
import numpy as np, yaml
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from edl_icp.dataset import load_split
from edl_icp.semantics import CLASS_NAMES
from edl_icp.sampling import stratified_mask, RANGE_EDGES

BLUE, ORANGE, INK, MUTED, GRID, BG = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
plt.rcParams.update({"figure.facecolor": BG, "axes.facecolor": BG, "axes.edgecolor": GRID, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK, "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
                     "font.size": 9, "savefig.dpi": 140})
FIG = ROOT / "docs/reports/fase1_figs"; FIG.mkdir(parents=True, exist_ok=True)
pct = lambda x, q: [float(np.percentile(x, p)) for p in q]

d = load_split(ROOT / "data/phase1_kiss_seq00", ROOT / "configs/splits_seq00.yaml", "train")
fr = d.pop("_frames")
rng = d["feat"][:, 0]
ok = d["valid"] & np.isfinite(d["d_plane"]) & np.isfinite(d["d_plane_est"])
planar = ok & (d["curv"] < 0.01)           # well-fitted planar map patch
S = {"n_points_train": int(len(rng)), "n_frames_train": int(len(fr["frame_id"])), "valid_frac": float(ok.mean()),
     "planar_patch_frac_of_valid": float(planar.sum() / ok.sum())}
Q = [50, 75, 90, 95, 99]
S["d_plane_ref_cm_valid"] = [x * 100 for x in pct(d["d_plane"][ok], Q)]
S["d_plane_est_cm_valid"] = [x * 100 for x in pct(d["d_plane_est"][ok], Q)]
S["d_plane_ref_cm_planar"] = [x * 100 for x in pct(d["d_plane"][planar], Q)]
S["d_plane_est_cm_planar"] = [x * 100 for x in pct(d["d_plane_est"][planar], Q)]
S["map_patch_rms_cm_planar"] = [x * 100 for x in pct(d["rms"][planar], [50, 90])]
S["p2p_cm_valid"] = [x * 100 for x in pct(d["p2p"][ok], Q)]
S["quantiles"] = Q

# ---- pose-level noise: ICP estimate vs GT-consistent reference (per frame)
Te, Tr = fr["T_est"], fr["T_ref"]
m = np.isfinite(Tr).all(axis=(1, 2))
dT = np.linalg.inv(Tr[m]) @ Te[m]
dt = np.linalg.norm(dT[:, :3, 3], axis=1) * 100
da = np.degrees(np.arccos(np.clip((np.trace(dT[:, :3, :3], axis1=1, axis2=2) - 1) / 2, -1, 1)))
S["pose_diff_est_vs_ref_trans_cm"] = pct(dt, [50, 90, 99]); S["pose_diff_est_vs_ref_rot_deg"] = pct(da, [50, 90, 99])

# ---- by range (planar subset)
rb = np.clip(np.searchsorted(RANGE_EDGES, rng, side="right") - 1, 0, len(RANGE_EDGES) - 2)
rows = []
for b in range(len(RANGE_EDGES) - 1):
    mm = planar & (rb == b)
    if mm.sum() < 50: continue
    rows.append(dict(range=f"{RANGE_EDGES[b]:.0f}-{min(RANGE_EDGES[b+1],100):.0f} m", n=int(mm.sum()),
                     ref_p50=float(np.median(d["d_plane"][mm]) * 100), ref_p90=float(np.percentile(d["d_plane"][mm], 90) * 100),
                     est_p50=float(np.median(d["d_plane_est"][mm]) * 100), est_p90=float(np.percentile(d["d_plane_est"][mm], 90) * 100)))
S["by_range_planar"] = rows
mid = np.array([5, 15, 25, 40, 70][:len(rows)])
p90 = np.array([r["ref_p90"] for r in rows]); p50 = np.array([r["ref_p50"] for r in rows])
A = np.c_[np.ones_like(mid), mid]; coef = np.linalg.lstsq(A, p50, rcond=None)[0]
S["median_vs_range_fit_cm"] = dict(a=float(coef[0]), b_per_m=float(coef[1]))
S["p90_spread_across_range_bins"] = float(p90.max() / p90.min())

# ---- by class
crow = []
for c in range(20):
    mm = ok & (d["cls"] == c)
    if mm.sum() < 200: continue
    crow.append(dict(cls=CLASS_NAMES[c], n=int(mm.sum()), frac_planar=float((planar & (d["cls"] == c)).sum() / mm.sum()),
                     ref_p50=float(np.median(d["d_plane"][mm]) * 100), ref_p90=float(np.percentile(d["d_plane"][mm], 90) * 100),
                     est_p50=float(np.median(d["d_plane_est"][mm]) * 100)))
S["by_class_valid"] = crow

# ---- noise floor + bins. Floor = median |plane error| at the ICP-aligned pose on planar patches (this is the part
# that no weighting can explain: sensor + map + quantisation noise). Bins double from that floor, like the original 1/2/4/8 cm.
floor = float(np.median(d["d_plane_est"][planar]))
S["noise_floor_cm"] = floor * 100
edges = floor * np.array([1.0, 2.0, 4.0, 8.0])
e = d["d_plane"]                                   # label = distance at the reference (GT-consistent) pose
bins = np.digitize(e, edges)                       # 0..4
CAP = 1.0                                          # winsorise: neighbourhood radius for the plane fit and > gate
ck, mass, mass_planar = [], [], []
for k in range(5):
    mk = ok & (bins == k)
    ck.append(float(np.sqrt(np.mean(np.minimum(e[mk], CAP) ** 2))) if mk.any() else float("nan"))
    mass.append(float(mk.sum() / ok.sum())); mass_planar.append(float((planar & (bins == k)).sum() / planar.sum()))
S["bins"] = dict(edges_m=edges.tolist(), ck_m=ck, mass_valid=mass, mass_planar=mass_planar, cap_m=CAP)
last_uncapped = float(np.sqrt(np.mean(e[ok & (bins == 4)] ** 2)))
S["bins"]["ck_last_uncapped_m"] = last_uncapped
y = bins[ok]
Rtrue = np.array(ck)[y] ** 2
S["R_ref"] = dict(mean_ck2=float(Rtrue.mean()), median_ck2=float(np.median(Rtrue)),
                  mean_e2_capped=float(np.mean(np.minimum(e[ok], CAP) ** 2)))

# ---- stratified sample (class x range) used for network training in Phase 2
keep = ok & stratified_mask(d["cls"], rng, cap=int(60000), seed=0)
S["stratified_cap60000_n"] = int(keep.sum())

(ROOT / "docs/reports/fase1_stats.json").write_text(json.dumps(S, indent=1))
(ROOT / "configs/bins_seq00.yaml").write_text(yaml.safe_dump(dict(
    note="Computed on TRAIN block of seq 00 by scripts/analyze_phase1.py (label = |plane distance| at GT-consistent reference pose)",
    edges_m=[float(x) for x in edges], c_k_m=ck, R_ref_m2=S["R_ref"]["median_ck2"], R_ref_mean_m2=S["R_ref"]["mean_ck2"], R_ref_note="median of ideal per-point R on TRAIN (mean saturates the m_alea clip for most points)", winsor_cap_m=CAP, noise_floor_m=floor)))

# ---- figures
fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
x = [r["range"] for r in rows]
for key, col, lab in [("ref", BLUE, "GT reference pose"), ("est", ORANGE, "ICP-aligned pose")]:
    ax[0].plot(x, [r[f"{key}_p50"] for r in rows], color=col, lw=2, marker="o", ms=5, label=f"{lab} (median)")
    ax[0].plot(x, [r[f"{key}_p90"] for r in rows], color=col, lw=2, ls="--", marker="o", ms=5, label=f"{lab} (P90)")
ax[0].set_ylabel("|distance to local map plane| [cm]"); ax[0].set_xlabel("range (planar map patches)")
ax[0].legend(frameon=False, fontsize=7)
lo = np.logspace(-3.3, 0, 200)
for arr, col, lab in [(d["d_plane"][ok], BLUE, "reference (GT)"), (d["d_plane_est"][ok], ORANGE, "ICP-aligned")]:
    ax[1].plot(lo * 100, [np.mean(arr <= v) for v in lo], color=col, lw=2, label=lab)
for v in edges: ax[1].axvline(v * 100, color=MUTED, lw=0.8, ls=":")
ax[1].set_xscale("log"); ax[1].set_xlabel("error [cm] (dotted: proposed bin edges)"); ax[1].set_ylabel("CDF"); ax[1].legend(frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig(FIG / "erro_vs_alcance_cdf.png"); plt.close(fig)

fig, ax = plt.subplots(figsize=(6.5, 4.2))
o = np.argsort([r["ref_p50"] for r in crow])
ax.barh([crow[i]["cls"] for i in o], [crow[i]["ref_p50"] for i in o], color=BLUE, height=0.6, label="median")
ax.scatter([crow[i]["ref_p90"] for i in o], [crow[i]["cls"] for i in o], color=ORANGE, zorder=3, s=22, label="P90")
ax.set_xlabel("|plane distance| at GT reference pose [cm]"); ax.legend(frameon=False, fontsize=8, loc="lower right")
fig.tight_layout(); fig.savefig(FIG / "erro_por_classe.png"); plt.close(fig)

fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
ax[0].bar(range(5), np.array(mass) * 100, color=BLUE, width=0.6)
lbl = [f"<{edges[0]*100:.1f}"] + [f"{edges[i]*100:.1f}-{edges[i+1]*100:.1f}" for i in range(3)] + [f">{edges[3]*100:.1f}"]
ax[0].set_xticks(range(5)); ax[0].set_xticklabels(lbl, fontsize=8); ax[0].set_xlabel("bin [cm]"); ax[0].set_ylabel("% of valid train points")
for i, v in enumerate(mass): ax[0].text(i, v * 100 + 0.6, f"{v*100:.1f}", ha="center", fontsize=8, color=INK)
ax[1].hist(dt, bins=40, color=BLUE); ax[1].set_xlabel("per-frame |t_est - t_ref| [cm]"); ax[1].set_ylabel("frames")
fig.tight_layout(); fig.savefig(FIG / "bins_e_ruido_pose.png"); plt.close(fig)

# ---- console summary (short)
f = lambda v: [round(x, 2) for x in v]
print("train pts", S["n_points_train"], "frames", S["n_frames_train"], "valid", round(S["valid_frac"], 3), "planar/valid", round(S["planar_patch_frac_of_valid"], 3))
print("d_plane ref cm valid  P50/75/90/95/99:", f(S["d_plane_ref_cm_valid"]))
print("d_plane est cm valid                  :", f(S["d_plane_est_cm_valid"]))
print("d_plane ref cm planar                 :", f(S["d_plane_ref_cm_planar"]))
print("d_plane est cm planar                 :", f(S["d_plane_est_cm_planar"]))
print("map patch rms cm planar P50/P90       :", f(S["map_patch_rms_cm_planar"]))
print("pose diff est vs ref: trans cm P50/90/99", f(S["pose_diff_est_vs_ref_trans_cm"]), " rot deg", f(S["pose_diff_est_vs_ref_rot_deg"]))
print("median-vs-range fit:", S["median_vs_range_fit_cm"], " p90 spread across range bins:", round(S["p90_spread_across_range_bins"], 2))
for r in rows: print("  ", {k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items()})
print("noise floor cm", round(floor * 100, 2), "edges cm", f(edges * 100), "c_k cm", f(np.array(ck) * 100), "mass", f(np.array(mass) * 100), "mass_planar", f(np.array(mass_planar) * 100))
print("c_last uncapped cm", round(last_uncapped * 100, 1), "R_ref (mean ck^2) m2", S["R_ref"], "-> rms cm", round(np.sqrt(S["R_ref"]["mean_ck2"]) * 100, 2))
for r in crow: print("  ", {k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items()})
print("stratified sample size", S["stratified_cap60000_n"])
