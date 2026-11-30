"""Seq 04 with the safeguard ON: x weight fraction (model normals), vs S and vs the plain variants (Part 1 numbers).
w = huber * m_final, m_final = max(m, w_floor) if |n_x| > tau_n and m < tau_w else m (n = dumped model normal at the final increment; the shader uses the
association of each ICP iteration, which can differ slightly). Also: share of inlier points where the safeguard acts and mean m before/after.
Output: experiments/observability_study/seq04_obs_check.md"""
import sys
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src')); from edl_icp.semantics import _LUT, CLASS_NAMES
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / "scripts")); import eval_kitti as K
ML = Path("/home/antonio/edl_icp_local"); R = ML / "obs04_obs"; R0 = ML / "obs04"; DATA = Path("/home/antonio/workspace/partilha_remota/datasets/kitti_odometry/dataset/sequences/04")
TAU_N, TAU_W, FLOOR = 0.7, 0.5, 0.8
MULT = {"KA": ML / "mult/A", "KB": ML / "mult/B", "CA": ML / "mult_cal/A", "CB": ML / "mult_cal/B", "PA": ML / "mult_p4s/A", "PB": ML / "mult_p4s/B"}
REC = np.dtype([("xyz", "<f4", 3), ("rr", "<f4"), ("dr", "<f4"), ("cr", "<f4"), ("re", "<f4"), ("de", "<f4"), ("ce", "<f4"), ("flags", "u1"), ("label", "u1"), ("pad", "<u2")])
GT = K.load("/home/antonio/workspace/partilha_remota/datasets/kitti_odometry/dataset/poses/04.txt")
def frac(dirs, cfg, obs):
    fx, act, m0, m1 = [], [], [], []; per_frame = []; cls_hit = np.zeros(20); cls_all = np.zeros(20); rng_hit = []; rng_all = []
    for f in sorted((dirs / cfg / "dump/04").glob("*.icp")):
        k = int(f.stem); a = np.fromfile(f, dtype=REC); n6 = np.fromfile(f.with_suffix(".nrm"), dtype=np.float32).reshape(-1, 6); s = (a["flags"] & 8) > 0; a, n6 = a[s], n6[s]
        if len(a) < 100: continue
        scan = np.fromfile(DATA / "velodyne" / f"{k:06d}.bin", dtype=np.float32).reshape(-1, 4)[:, :3]; d, idx = cKDTree(scan).query(a["xyz"], workers=4); ok = d < 1e-4; a, n6, idx = a[ok], n6[ok], idx[ok]
        m = np.ones(len(a), np.float32) if cfg == "S" else np.fromfile(MULT[cfg] / "04" / f"{k:06d}.mult", dtype=np.float32)[idx]
        nx = n6[:, 3] / np.maximum(np.linalg.norm(n6[:, 3:6], axis=1), 1e-9); mf = m.copy(); hit = (np.abs(nx) > TAU_N) & (m < TAU_W) if obs else np.zeros(len(m), bool)
        mf[hit] = np.maximum(m[hit], FLOOR); w = np.minimum(1.0, 0.5 / np.maximum(np.abs(a["re"]), 1e-9)) * mf
        cl = _LUT[a["label"].astype(np.uint16)]; r_ = np.linalg.norm(a["xyz"], axis=1)
        per_frame.append((k, int(hit.sum()), len(a), float(r_[hit].mean()) if hit.any() else np.nan)); cls_hit += np.bincount(cl[hit], minlength=20); cls_all += np.bincount(cl, minlength=20); rng_hit.append(r_[hit]); rng_all.append(r_)
        fx.append((w * nx ** 2).sum() / w.sum()); act.append(hit.mean()); m0.append(m.mean()); m1.append(mf.mean())
    return np.mean(fx), np.mean(act), np.mean(m0), np.mean(m1), per_frame, cls_hit, cls_all, np.concatenate(rng_hit), np.concatenate(rng_all)
S = frac(R0, "S", False)[0]; rows = []; extra = {}
for c in MULT:
    p = frac(R0, c, False); o = frac(R, c, True) if (R / c / "dump/04").exists() else (np.nan,) * 9; extra[c] = o
    t = lambda d: K.kitti_rpe(GT, K.load(d / c / "poses/04.txt"))[0]
    rows.append((c, p[0], o[0], o[1], o[2], o[3], t(R0), t(R) if (R / c / "poses/04.txt").exists() else np.nan))
txt = ["# Seq 04: fração de peso em x com a salvaguarda (normais do modelo)", "", f"S (referência): w_frac_x = {S:.4f}. Parâmetros: tau_n={TAU_N}, tau_w={TAU_W}, w_floor={FLOOR}.", "",
       "| variante | w_frac_x sem obs | w_frac_x com obs | (com obs)/S | pontos onde a salvaguarda atua | m médio antes → depois | translação 04 sem obs → com obs (%) |", "|---|---|---|---|---|---|---|"]
for c, p, o, act, m0, m1, t0, t1 in rows: txt.append(f"| {c} | {p:.4f} | {o:.4f} | {o / S:.2f} | {100 * act:.1f} % | {m0:.3f} → {m1:.3f} | {t0:.3f} → {t1:.3f} |")
import csv
with open(ROOT / "experiments/observability_study/seq04_obs_intervention_per_frame.csv", "w", newline="") as fh:
    wr = csv.writer(fh); wr.writerow(["variant", "frame", "points_touched", "inliers", "mean_range_of_touched_m"])
    for c, o in extra.items():
        for k, nh, n, r in o[4]: wr.writerow([c, k, nh, n, f"{r:.2f}"])
txt += ["", "## Dimensão da intervenção (regra apanha: |n_x| > tau_n e m < tau_w)", "", "| variante | pontos tocados por frame (média / mediana / máx) | % dos inliers | alcance médio dos tocados vs de todos (m) |", "|---|---|---|---|"]
for c, o in extra.items():
    nh = np.array([x[1] for x in o[4]]); n = np.array([x[2] for x in o[4]]); txt.append(f"| {c} | {nh.mean():.0f} / {np.median(nh):.0f} / {nh.max()} | {100 * nh.sum() / n.sum():.2f} % | {o[7].mean():.1f} vs {o[8].mean():.1f} |")
txt += ["", "## Pontos tocados por classe semântica (percentagem do total de tocados; entre parênteses, a percentagem dessa classe nos inliers)", ""]
top = sorted(range(20), key=lambda i: -sum(extra[c][5][i] for c in extra))[:8]
txt += ["| variante | " + " | ".join(CLASS_NAMES[i] for i in top) + " | outras |", "|---|" + "---|" * (len(top) + 1)]
for c, o in extra.items():
    h = o[5] / max(o[5].sum(), 1); a_ = o[6] / o[6].sum(); txt.append(f"| {c} | " + " | ".join(f"{100 * h[i]:.1f} % ({100 * a_[i]:.1f} %)" for i in top) + f" | {100 * (1 - h[top].sum()):.1f} % |")
txt += ["", "w = huber · m; a normal é a do modelo na associação final (aproximação da do shader). Sem C_semantic."]
(ROOT / "experiments/observability_study/seq04_obs_check.md").write_text("\n".join(txt) + "\n"); print("\n".join(txt))
