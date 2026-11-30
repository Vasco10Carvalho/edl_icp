"""Phase 4 diagnostic (no SuMa++ run): why are the SuMa++ multipliers saturated (median 1.75)?
Evaluates the Phase 3 models on the SAME scans with three point selections and reports the distribution of m:
  raw    = all raw points as queries (what p4_make_mult.py fed to SuMa++)
  kiss   = KISS-ICP `source` points (range filter + voxel downsample) = the points the model was trained/calibrated on
  proj   = approx. SuMa++ spherical projection winners (900x64, fov +3/-25 deg, nearest point per pixel)
Usage: python scripts/p4_diag_mult.py out.json 04:0,100 06:0,500 ...
"""
import json, sys
from pathlib import Path
import numpy as np, yaml
from scipy.spatial import cKDTree
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
from edl_icp.model_io import ModelWeights            # noqa: E402
from edl_icp.semantics import load_predicted_classes # noqa: E402
from kiss_icp.config import load_config
from kiss_icp.kiss_icp import KissICP
from kiss_icp.datasets import dataset_factory
import sys as _sys; _sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src")); from edl_icp.paths import KITTI_ROOT
DATA = KITTI_ROOT
folds = yaml.safe_load(open(ROOT / "configs/phase3.yaml"))["folds"]
fold_of = lambda s: [f for f, ss in folds.items() if s in ss][0]

def proj_winners(p, W=900, H=64, up=3.0, down=-25.0):
    r = np.linalg.norm(p, axis=1); yaw = np.arctan2(p[:, 1], p[:, 0]); pitch = np.arcsin(p[:, 2] / np.maximum(r, 1e-6))
    fov = np.radians(up - down); u = np.floor(0.5 * (1 - yaw / np.pi) * W).astype(int)
    v = np.floor((1 - (pitch - np.radians(down)) / fov) * H).astype(int)
    ok = (u >= 0) & (u < W) & (v >= 0) & (v < H); idx = np.where(ok)[0]
    pix = v[idx] * W + u[idx]; o = np.lexsort((r[idx], pix)); idx, pix = idx[o], pix[o]
    first = np.r_[True, pix[1:] != pix[:-1]]
    return idx[first]

def stats(m):
    return dict(n=int(len(m)), median=float(np.median(m)), mean=float(m.mean()), sat_hi=float((m >= 1.74).mean()), sat_lo=float((m <= 0.26).mean()))

if __name__ == "__main__":
    out = sys.argv[1]; jobs = [(a.split(":")[0], [int(x) for x in a.split(":")[1].split(",")]) for a in sys.argv[2:]]
    odo = KissICP(config=load_config(None)); res = []
    for seq, idxs in jobs:
        ds = dataset_factory(dataloader="kitti", data_dir=DATA, sequence=seq)
        mws = {v: ModelWeights.load(str(ROOT / f"experiments/2026-11-23_p3_{fold_of(seq)}_{v}/model.pt")) for v in "AB"}
        for i in idxs:
            fr, ts = ds[i]; cls_all = load_predicted_classes(DATA, seq, i, "rangenet")
            pre = odo.preprocessor.preprocess(fr, ts, np.eye(4)); source, _ = odo.voxelize(pre)
            keep = (np.linalg.norm(fr, axis=1) < odo.config.data.max_range) & (np.linalg.norm(fr, axis=1) > odo.config.data.min_range)
            cls_pre = cls_all[keep]; tp = cKDTree(pre); _, si = tp.query(source, workers=-1)
            raw = fr.astype(np.float64); traw = cKDTree(raw); w = proj_winners(raw)
            for v, mw in mws.items():
                sel = {"raw": mw(raw, raw, cls_all, traw), "kiss": mw(pre, source, cls_pre[si], tp), "proj": mw(raw, raw[w], cls_all[w], traw)}
                r = dict(seq=seq, scan=i, model=v, **{k: stats(m) for k, m in sel.items()}); res.append(r)
                print(seq, i, v, " ".join(f"{k}: med {s['median']:.2f} mean {s['mean']:.2f} hi {s['sat_hi']:.2f} lo {s['sat_lo']:.2f} (n={s['n']})" for k, s in [(k, r[k]) for k in ("raw", "kiss", "proj")]), flush=True)
    json.dump(res, open(out, "w"), indent=1)
