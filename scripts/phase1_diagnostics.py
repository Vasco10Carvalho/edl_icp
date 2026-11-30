"""Phase 1 diagnostics (summaries only): (1) where the est-vs-ref pose difference comes from,
(2) how predictable the bin label is from trivial lookups (class x range[, curvature]) fitted on TRAIN and scored on VAL,
(3) correlation of the ICP residual with the label (motivates the 'no residual' architecture)."""
import sys
from pathlib import Path
import numpy as np, yaml
from scipy.stats import spearmanr
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
from edl_icp.dataset import load_split
from edl_icp.sampling import RANGE_EDGES

root, sp = ROOT / "data/phase1_kiss_seq00", ROOT / "configs/splits_seq00.yaml"
bins = yaml.safe_load(open(ROOT / "configs/bins_seq00.yaml")); edges = np.array(bins["edges_m"])
tr, va = load_split(root, sp, "train"), load_split(root, sp, "val")

# (1) pose-difference decomposition (train frames), in the sensor/lidar frame of the reference pose (x fwd, y left, z up)
F = tr["_frames"]; m = np.isfinite(F["T_ref"]).all(axis=(1, 2))
dT = np.linalg.inv(F["T_ref"][m]) @ F["T_est"][m]
step = np.linalg.norm(np.linalg.inv(F["T_init"][m]) @ F["T_est"][m] @ np.eye(4) - np.eye(4), axis=(1, 2))  # unused guard
spd = np.linalg.norm((np.linalg.inv(np.roll(F["T_est"], 1, 0)) @ F["T_est"])[m][:, :3, 3], axis=1)   # est step length [m]
c = np.abs(dT[:, :3, 3]) * 100
print("pose diff est vs ref, |component| cm  median / P90  (x fwd, y left, z up):",
      [(round(float(np.median(c[:, i])), 2), round(float(np.percentile(c[:, i], 90)), 2)) for i in range(3)])
print("per-frame step length median %.2f m ; diff/step median %.2f %% (RPE of KISS on seq00 is 0.53 %%)" %
      (np.median(spd), np.median(np.linalg.norm(dT[:, :3, 3], axis=1) / np.maximum(spd, 0.05)) * 100))

# (2) lookup predictability of the bin label
def lab(d):
    ok = d["valid"] & np.isfinite(d["d_plane"]); return ok, np.digitize(d["d_plane"], edges)
def key(d, fine):
    rb = np.clip(np.searchsorted(RANGE_EDGES, d["feat"][:, 0], side="right") - 1, 0, 4)
    k = d["cls"].astype(int) * 5 + rb
    if fine:
        cb = np.digitize(d["feat"][:, 2], [0.002, 0.005, 0.01, 0.02, 0.05, 0.1])      # scan-side curvature
        k = k * 8 + cb
    return k
okt, yt = lab(tr); okv, yv = lab(va)
ck = np.array(bins["c_k_m"])
print("val: chance (majority bin) acc %.3f" % (np.bincount(yv[okv]).max() / okv.sum()))
for fine, name in [(False, "class x range"), (True, "class x range x scan-curvature")]:
    kt, kv = key(tr, fine)[okt], key(va, fine)[okv]
    nk = max(kt.max(), kv.max()) + 1
    tab = np.zeros((nk, 5)); np.add.at(tab, (kt, yt[okt]), 1)
    pred = np.where(tab.sum(1) > 0, tab.argmax(1), 2)
    P = (tab + 1) / (tab + 1).sum(1, keepdims=True)
    R_pred = (P * ck ** 2).sum(1)[kv]; R_true = ck[yv[okv]] ** 2
    ece_mass = None
    print(f"val: lookup[{name}] bin acc {np.mean(pred[kv] == yv[okv]):.3f} | "
          f"Spearman(R_pred, label e) {spearmanr(R_pred, va['d_plane'][okv]).correlation:.3f} | cells {int((tab.sum(1) > 0).sum())}")

# (3) ICP residual vs label (train, last saved iteration; point-to-point distance to the closest map point)
r_last = tr["cdist"][:, 2]; ok = okt & np.isfinite(r_last) & np.isfinite(tr["d_plane_est"])
print("last-iteration ICP residual vs label  Spearman: ref %.3f  est %.3f | frac with correspondence %.3f" %
      (spearmanr(r_last[ok], tr["d_plane"][ok]).correlation, spearmanr(r_last[ok], tr["d_plane_est"][ok]).correlation,
       float(np.isfinite(r_last).mean())))
r_first = tr["cdist"][:, 0]; ok0 = okt & np.isfinite(r_first)
print("first-iteration residual vs label Spearman ref %.3f" % spearmanr(r_first[ok0], tr["d_plane"][ok0]).correlation)
