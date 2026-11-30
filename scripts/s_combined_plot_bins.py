"""BEV map of a KITTI sequence coloured by (a) RangeNet class, (b) predicted residual bin (argmax of the net, P network variant A),
(c) expected residual R, (d) multiplier m. Scans every STEP frames, GT poses, voxel-thinned.
usage: python scripts/s_combined_plot_bins.py <seq> [step] [max_frames]"""
import sys, glob
from pathlib import Path
import numpy as np, torch
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from scipy.spatial import cKDTree
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
from edl_icp.model_io import ModelWeights, raw_to_input, multiplier
from edl_icp.features import point_features
from edl_icp.semantics import _LUT
import yaml
import sys as _sys; _sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src")); from edl_icp.paths import KITTI_ROOT
DATA = KITTI_ROOT
seq = sys.argv[1]; step = int(sys.argv[2]) if len(sys.argv) > 2 else 10; maxf = int(sys.argv[3]) if len(sys.argv) > 3 else 10**9
folds = yaml.safe_load(open(ROOT / "configs/phase3.yaml"))["folds"]; fold = [f for f, s in folds.items() if seq in s][0]
mw = ModelWeights.load(str(ROOT / f"experiments/2026-11-26_p4s_{fold}_A/model.pt")); torch.set_num_threads(2)
calib = {l.split(":")[0]: np.array(l.split(":")[1].split(), float) for l in open(DATA / "sequences" / seq / "calib.txt") if ":" in l}
Tr = np.eye(4); Tr[:3, :] = calib["Tr"].reshape(3, 4)
P = np.loadtxt(DATA / "poses" / f"{seq}.txt").reshape(-1, 3, 4)
files = sorted((DATA / "sequences" / seq / "velodyne").glob("*.bin"))[:maxf:step]
XY, CLS, BIN, RR, MM = [], [], [], [], []
for f in files:
    i = int(f.stem); pts = np.fromfile(f, np.float32).reshape(-1, 4)[:, :3].astype(np.float64)
    raw = np.fromfile(DATA / "sequences" / seq / "labels_rangenet" / (f.stem + ".label"), np.uint32); cls = _LUT[(raw & 0xFFFF).astype(np.uint16)]
    tree = cKDTree(pts); feat = point_features(pts, pts, tree, k=mw.k, radius=mw.r)
    with torch.no_grad():
        z, h = mw.net(torch.from_numpy(raw_to_input(feat, cls, mw.stats)), with_latent=True)
        m, aux = multiplier(mw.net, z, h, mw.ck, mw.R_ref, mw.clip, density=mw.density, mode=mw.mode)
        pbar, _ = mw.net.probs_alpha(z)
    T = np.eye(4); T[:3, :] = P[i]; Tw = T @ Tr   # lidar -> world (GT)
    w = (Tw[:3, :3] @ pts.T).T + Tw[:3, 3]
    key = np.floor(w[:, :2] / 0.25).astype(np.int64); _, u = np.unique(key, axis=0, return_index=True)  # one point per 25 cm cell
    XY.append(w[u][:, [0, 2]]); CLS.append(cls[u]); BIN.append(pbar.argmax(-1).numpy()[u]); RR.append(aux["R"].numpy()[u]); MM.append(m.numpy()[u])
    print(f"scan {i} ok", flush=True)
XY = np.concatenate(XY); CLS = np.concatenate(CLS); BIN = np.concatenate(BIN); RR = np.concatenate(RR); MM = np.concatenate(MM)
fig, ax = plt.subplots(1, 4, figsize=(20, 12)); sk = dict(s=0.6, linewidths=0, rasterized=True)
a = ax[0].scatter(XY[:, 0], XY[:, 1], c=CLS, cmap="tab20", **sk); ax[0].set_title("classe RangeNet")
cm = ListedColormap(["#2c7bb6", "#abd9e9", "#ffffbf", "#fdae61", "#d7191c"]); bn = BoundaryNorm(np.arange(-0.5, 5), 5)
b = ax[1].scatter(XY[:, 0], XY[:, 1], c=BIN, cmap=cm, norm=bn, **sk); cb = plt.colorbar(b, ax=ax[1], ticks=range(5), fraction=0.04)
cb.ax.set_yticklabels(["bin0 <1.8cm", "bin1 1.8–3.6", "bin2 3.6–7.2", "bin3 7.2–14.4", "bin4 >14.4"]); ax[1].set_title("bin previsto (argmax) — rede P-A")
c = ax[2].scatter(XY[:, 0], XY[:, 1], c=RR, cmap="viridis", vmin=0, vmax=np.percentile(RR, 98), **sk); plt.colorbar(c, ax=ax[2], fraction=0.04); ax[2].set_title("R esperado (m²)")
d = ax[3].scatter(XY[:, 0], XY[:, 1], c=MM, cmap="RdYlGn", vmin=0.25, vmax=1.75, **sk); plt.colorbar(d, ax=ax[3], fraction=0.04); ax[3].set_title("multiplicador m (original, 0.25–1.75)")
for x in ax: x.set_aspect("equal"); x.set_xlabel("x (m)"); x.set_ylabel("z (m)"); x.grid(alpha=.2)
fig.suptitle(f"seq {seq}, fold {fold}, 1 scan em {step}, poses GT, vista de cima (BEV)")
out = ROOT / f"experiments/s_combined/plots/bins_map_seq{seq}.png"; fig.tight_layout(); fig.savefig(out, dpi=110); print(out)
print("fração por bin:", np.bincount(BIN, minlength=5) / len(BIN))
