"""Seq 00: RangeNet++ label quality/stability in the windows where S degrades vs control windows.
Windows (frames): from diag_seq00_critical_windows.txt / window_errors.csv. Predicted labels = labels_rangenet (99.99% equal to the online ones);
GT labels = labels/ (used ONLY here for characterisation, never in any odometry run).
Per sampled frame: accuracy vs GT (GT!=0), class histogram, ground-height inconsistency, GT-moving points predicted static/dynamic,
temporal consistency (label agreement of GT-pose-aligned nearest neighbours between t and t+1; static GT points only; same measure on GT labels as reference).
Outputs experiments/diag_seq04_seq00/seq00/{label_window_stats.csv, label_frame_stats.csv, fig_labels_*.png}"""
import sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.spatial import cKDTree
from scipy.stats import spearmanr
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from edl_icp.semantics import _LUT, CLASS_NAMES    # noqa: E402
import eval_kitti as K                              # noqa: E402
import sys as _sys; _sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src")); from edl_icp.paths import KITTI_ROOT, WORK_DIR
DS = KITTI_ROOT; SEQ = DS / "sequences/00"; OUT = ROOT / "experiments/diag_seq04_seq00/seq00"
GT = K.load(DS / "poses/00.txt")
Tr = np.eye(4); Tr[:3, :] = np.array([float(x) for x in [l for l in open(SEQ / "calib.txt") if l.startswith("Tr:")][0].split()[1:]]).reshape(3, 4)
Tv = np.stack([np.linalg.inv(Tr) @ g @ Tr for g in GT])          # velodyne-frame poses
WIN = {"A_lc_onset": (0, 120), "B_lc_growth": (120, 640), "C_lc_event": (1189, 1440), "D1_noLC_worst": (1956, 2070), "D2_noLC_worst": (2967, 3080),
       "D3_noLC_worst": (3324, 3460), "Z_control": (2200, 2400), "ALL": (0, 4541)}
GROUND = [9, 10, 11, 12, 17]; MOVABLE = [1, 2, 3, 4, 5, 6, 7, 8]
def load(i):
    p = np.fromfile(SEQ / "velodyne" / f"{i:06d}.bin", dtype=np.float32).reshape(-1, 4)[:, :3]
    pr = np.fromfile(SEQ / "labels_rangenet" / f"{i:06d}.label", dtype=np.uint32); gt = np.fromfile(SEQ / "labels" / f"{i:06d}.label", dtype=np.uint32)
    return p, _LUT[(pr & 0xFFFF).astype(np.uint16)], _LUT[(gt & 0xFFFF).astype(np.uint16)], (gt & 0xFFFF) >= 252
def frame_stats(i, step_next=1):
    p, pr, gc, mv = load(i); ok = gc != 0
    r = dict(frame=i, n=len(p), acc=(pr[ok] == gc[ok]).mean(), acc_static=(pr[ok & ~mv] == gc[ok & ~mv]).mean(),
             gt_moving=mv.mean(), gt_moving_pred_static=(~np.isin(pr[mv], MOVABLE)).mean() if mv.any() else np.nan,
             pred_movable_gt_static=(np.isin(pr, MOVABLE) & ~mv & ok & ~np.isin(gc, MOVABLE)).mean(),
             ground_high=(np.isin(pr, GROUND) & (p[:, 2] > -1.2)).sum() / max(np.isin(pr, GROUND).sum(), 1),     # 'ground' labels >0.5 m above the road plane (sensor ~1.73 m)
             nonground_low=(~np.isin(pr, GROUND) & (pr != 0) & (p[:, 2] < -1.9)).sum() / max((pr != 0).sum(), 1), unlabeled=(pr == 0).mean())
    p2, pr2, gc2, mv2 = load(i + step_next)
    T = np.linalg.inv(Tv[i + step_next]) @ Tv[i]; q = p @ T[:3, :3].T + T[:3, 3]
    d, j = cKDTree(p2).query(q, workers=4); m = (d < 0.25) & ~mv & ~mv2[j] & ok & (gc2[j] != 0)
    r["cons_pred"] = (pr[m] == pr2[j[m]]).mean() if m.any() else np.nan; r["cons_gt"] = (gc[m] == gc2[j[m]]).mean() if m.any() else np.nan
    r["cons_matched"] = m.mean(); r["hist"] = np.bincount(pr, minlength=20) / len(pr)
    return r
# per-frame incremental error of the no-LC run (for the correlation with label metrics)
est = K.load(WORK_DIR / "suma_runs/nolc_S_r1/poses/00.txt")
inc_err = np.zeros(len(est))
for i in range(1, len(est)):
    E = np.linalg.inv(np.linalg.inv(est[i - 1]) @ est[i]) @ (np.linalg.inv(GT[i - 1]) @ GT[i]); inc_err[i] = np.linalg.norm(E[:3, 3])
frames = sorted({f for a, b in WIN.values() for f in range(a, min(b, 4540), 5 if (a, b) != (0, 4541) else 20)})
FS = {f: frame_stats(f) for f in frames}
import csv
with open(OUT / "label_frame_stats.csv", "w", newline="") as f:
    keys = [k for k in next(iter(FS.values())) if k != "hist"]; w = csv.writer(f); w.writerow(keys + ["inc_err_noLC_m"] + [f"frac_{c}" for c in CLASS_NAMES])
    for k in sorted(FS): w.writerow([FS[k][x] for x in keys] + [inc_err[k]] + list(FS[k]["hist"]))
rows = []
for name, (a, b) in WIN.items():
    fr = [FS[k] for k in FS if a <= k < b]; g = lambda key: np.nanmean([x[key] for x in fr])
    rows.append(dict(window=name, frames=f"{a}-{b}", n_frames=len(fr), acc=g("acc"), acc_static=g("acc_static"), gt_moving=g("gt_moving"), gt_moving_pred_static=g("gt_moving_pred_static"),
                     pred_movable_gt_static=g("pred_movable_gt_static"), ground_high=g("ground_high"), nonground_low=g("nonground_low"), unlabeled=g("unlabeled"),
                     cons_pred=g("cons_pred"), cons_gt=g("cons_gt"), flip_excess=g("cons_gt") - g("cons_pred"), inc_err_noLC_mm=1e3 * np.mean([inc_err[x["frame"]] for x in fr]),
                     **{f"h_{CLASS_NAMES[c]}": np.mean([x["hist"][c] for x in fr]) for c in (1, 9, 11, 13, 15, 16, 17, 18, 19)}))
with open(OUT / "label_window_stats.csv", "w", newline="") as f:
    wr = csv.DictWriter(f, list(rows[0])); wr.writeheader(); wr.writerows(rows)
print("window | frames | acc | acc_static | gt_moving | gt_mov->static | pred_mov(gt static) | ground_high | nonground_low | cons_pred | cons_gt | excess | inc_err mm")
for r in rows: print(r["window"], r["frames"], " | ".join("%.4f" % r[k] for k in ["acc", "acc_static", "gt_moving", "gt_moving_pred_static", "pred_movable_gt_static", "ground_high", "nonground_low", "cons_pred", "cons_gt", "flip_excess"]), "%.1f" % r["inc_err_noLC_mm"])
ks = sorted(FS); ie = np.array([inc_err[k] for k in ks])
print("\nSpearman(per-frame metric, incremental error of the noLC run) over %d sampled frames:" % len(ks))
for key in ["acc", "acc_static", "gt_moving", "ground_high", "nonground_low", "cons_pred", "unlabeled"]:
    v = np.array([FS[k][key] for k in ks]); ok = ~np.isnan(v); print(f"  {key}: rho={spearmanr(v[ok], ie[ok]).correlation:+.3f}")
# overlays
cmap = plt.get_cmap("tab20")
for name, (a, b) in WIN.items():
    if name == "ALL": continue
    i = (a + b) // 2; p, pr, gc, mv = load(i)
    fig, ax = plt.subplots(1, 3, figsize=(18, 6), sharex=True, sharey=True)
    for a_, lab, t in [(ax[0], pr, "RangeNet++"), (ax[1], gc, "GT")]:
        a_.scatter(p[:, 1], p[:, 0], c=lab, cmap=cmap, vmin=0, vmax=19, s=0.6); a_.set_title(f"{name} frame {i}: {t}")
    bad = (pr != gc) & (gc != 0); ax[2].scatter(p[~bad, 1], p[~bad, 0], c="lightgray", s=0.4); ax[2].scatter(p[bad, 1], p[bad, 0], c="r", s=0.8); ax[2].scatter(p[mv, 1], p[mv, 0], c="b", s=2)
    ax[2].set_title("red: pred != GT; blue: GT moving; acc=%.3f" % (pr[gc != 0] == gc[gc != 0]).mean())
    for a_ in ax: a_.set_aspect("equal"); a_.set_xlim(-40, 40); a_.set_ylim(-40, 60)
    plt.tight_layout(); plt.savefig(OUT / f"fig_labels_{name}.png", dpi=90); plt.close()
fig, ax = plt.subplots(1, 3, figsize=(17, 4.5)); x = np.array(ks)
ax[0].plot(x, [FS[k]["acc"] for k in ks], ".", ms=3); ax[0].set_title("accuracy vs GT"); ax[1].plot(x, [FS[k]["cons_pred"] for k in ks], ".", ms=3, label="pred"); ax[1].plot(x, [FS[k]["cons_gt"] for k in ks], ".", ms=3, label="GT"); ax[1].legend(); ax[1].set_title("label consistency t->t+1")
ax[2].plot(x, 1e3 * ie, ".", ms=3); ax[2].set_title("incremental error (noLC), mm")
for a_ in ax: a_.set_xlabel("frame")
plt.tight_layout(); plt.savefig(OUT / "fig_labels_vs_frame.png", dpi=100)
