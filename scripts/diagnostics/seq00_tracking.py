"""Seq 00: per-frame tracking CSVs of S with loop closure (LC) and without (noLC), instrumented build (edl4p). Compares them frame by frame
(first frame where tracking differs), evaluates both trajectories (devkit) and summarises tracking statistics (iterations, valid/inlier counts, fallbacks)
inside the critical windows vs the rest. Output: experiments/diag_seq04_seq00/seq00/tracking_summary.txt"""
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / "scripts")); import eval_kitti as K
import sys as _sys; _sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src")); from edl_icp.paths import KITTI_ROOT, WORK_DIR
D = (WORK_DIR / "diag00"); GT = K.load(KITTI_ROOT / "poses/00.txt")
L = np.genfromtxt(D / "S_lc/logs/tracking_00.csv", delimiter=",", names=True); N = np.genfromtxt(D / "S_nolc/logs/tracking_00.csv", delimiter=",", names=True)
out = []; P = out.append
for nm, d in (("S_lc", "S_lc"), ("S_nolc", "S_nolc")):
    t, r, _ = K.kitti_rpe(GT, K.load(D / d / "poses/00.txt")); P(f"{nm} (instrumented build): devkit {t:.3f} % | {r:.3f} deg/100m")
n = min(len(L), len(N)); cols = [c for c in L.dtype.names if c.startswith("final_increment")]
dd = np.max(np.abs(np.stack([L[c][:n] - N[c][:n] for c in cols], 1)), axis=1)
P(f"frames compared: {n}; final increment bit-identical up to frame {int(np.argmax(dd > 0)) - 1}; first differing frame {int(np.argmax(dd > 0))}")
P(f"max |increment difference| after that: {dd.max():.3f}; frames with difference > 1 mm: {(dd > 1e-3).sum()}")
WIN = {"A_lc_onset": (0, 120), "B_lc_growth": (120, 640), "C_lc_event": (1189, 1440), "D1_noLC_worst": (1956, 2070), "D2_noLC_worst": (2967, 3080), "D3_noLC_worst": (3324, 3460),
       "Z_control": (2200, 2400), "ALL": (0, n)}
def st(a, lo, hi):
    s = slice(lo, hi); i = a["primary_iterations"][s]
    return (hi - lo, i.mean(), (i >= 33).mean(), a["primary_valid"][s].mean(), a["primary_inlier"][s].mean(), np.mean(a["primary_outlier"][s] / (a["primary_outlier"][s] + a["primary_inlier"][s])),
            a["fallback_triggered"][s].sum(), 1e3 * np.mean(a["t_err"][s]), np.degrees(np.mean(a["r_err"][s])))
P("\nwindow | run | frames | iters | frac cap | valid | inliers | outlier ratio | fallbacks | mean t_err(mm, vs guess) | mean r_err (deg)")
for w, (lo, hi) in WIN.items():
    for nm, a in (("noLC", N), ("LC", L)):
        P(w + " | " + nm + " | " + " | ".join(f"{x:.3g}" for x in st(a, lo, min(hi, n))))
P("\nfallback (lost track) frames: LC " + str(np.nonzero(L["fallback_triggered"] > 0)[0].tolist()) + " ; noLC " + str(np.nonzero(N["fallback_triggered"] > 0)[0].tolist()))
Path(ROOT / "experiments/diag_seq04_seq00/seq00/tracking_summary.txt").write_text("\n".join(out) + "\n"); print("\n".join(out))
