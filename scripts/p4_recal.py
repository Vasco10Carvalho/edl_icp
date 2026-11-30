"""Phase 4 point 1: recalibrate R_ref per fold and variant on the SuMa++ point selection (projection winners) of the TRAIN sequences.
R_ref_new = median over winners of R = pbar . c_k^2 (c_k kept: recomputing it needs ground-truth plane labels on these points,
which only exist after the point-2 extraction). Only TRAIN sequences of the fold are used (no leakage).
Writes experiments/2026-11-26_p4_recal/<fold>_<variant>/model.pt (R_ref replaced, rest identical) and recal.json.
Usage: python scripts/p4_recal.py [--every 20]
"""
import argparse, json, sys
from pathlib import Path
import numpy as np, torch, yaml
from scipy.spatial import cKDTree
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from edl_icp.model_io import ModelWeights, raw_to_input, multiplier   # noqa: E402
from edl_icp.features import point_features                           # noqa: E402
from edl_icp.semantics import load_predicted_classes                   # noqa: E402
from p4_diag_mult import proj_winners                                  # noqa: E402
import sys as _sys; _sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src")); from edl_icp.paths import KITTI_ROOT
DATA = KITTI_ROOT
OUTD = ROOT / "experiments/2026-11-26_p4_recal"

def predicted_R(mw, scan, cls, w):
    tree = cKDTree(scan)
    feat = point_features(scan, scan[w], tree, k=mw.k, radius=mw.r)
    x = torch.from_numpy(raw_to_input(feat, cls[w], mw.stats))
    with torch.no_grad():
        z, h = mw.net(x, with_latent=True)
        m, info = multiplier(mw.net, z, h, mw.ck, mw.R_ref, mw.clip, density=mw.density, mode=mw.mode)
    return info["R"].numpy().astype(np.float64), m.numpy()

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--every", type=int, default=20); ap.add_argument("--folds", nargs="+", default=["F1", "F2", "F3", "F4"]); a = ap.parse_args()
    torch.set_num_threads(2); out = {}
    for fold in a.folds:
        fj = json.load(open(ROOT / f"experiments/2026-11-23_p3_{fold}_A/fold.json"))
        mws = {v: ModelWeights.load(str(ROOT / f"experiments/2026-11-23_p3_{fold}_{v}/model.pt")) for v in "AB"}
        Rs = {v: [] for v in "AB"}
        for seq in fj["train_seqs"]:
            lo, hi = fj["ranges"][seq]["train"]
            for i in range(lo, hi, a.every):
                scan = np.fromfile(DATA / "sequences" / seq / "velodyne" / f"{i:06d}.bin", dtype=np.float32).reshape(-1, 4)[:, :3].astype(np.float64)
                cls = load_predicted_classes(DATA, seq, i, "rangenet"); w = proj_winners(scan)
                for v in "AB":
                    Rs[v].append(predicted_R(mws[v], scan, cls, w)[0])
        for v in "AB":
            R = np.concatenate(Rs[v]); new = float(np.median(R)); mw = mws[v]
            ck = torch.load(ROOT / f"experiments/2026-11-23_p3_{fold}_{v}/model.pt", weights_only=False); old = ck["R_ref"]; ck["R_ref"] = new
            ck["extra"] = dict(ck["extra"], recal=dict(R_ref_old=old, R_ref_new=new, n_points=int(len(R)), every=a.every, selection="projection winners, train seqs"))
            d = OUTD / f"{fold}_{v}"; d.mkdir(parents=True, exist_ok=True); torch.save(ck, d / "model.pt")
            mw2 = ModelWeights.load(str(d / "model.pt")); ms = []
            for seq in fj["train_seqs"][:3]:                                   # check on a few TRAIN scans: new median of m
                lo, hi = fj["ranges"][seq]["train"]
                for i in range(lo, hi, a.every * 10):
                    scan = np.fromfile(DATA / "sequences" / seq / "velodyne" / f"{i:06d}.bin", dtype=np.float32).reshape(-1, 4)[:, :3].astype(np.float64)
                    cls = load_predicted_classes(DATA, seq, i, "rangenet"); ms.append(predicted_R(mw2, scan, cls, proj_winners(scan))[1])
            m = np.concatenate(ms)
            out[f"{fold}_{v}"] = dict(R_ref_old=old, R_ref_new=new, ratio=new / old, n_points=int(len(R)), c_k=ck["ck"],
                                     m_median=float(np.median(m)), m_mean=float(m.mean()), sat_hi=float((m >= 1.74).mean()), sat_lo=float((m <= 0.26).mean()))
            print(fold, v, json.dumps({k: (round(x, 5) if isinstance(x, float) else x) for k, x in out[f"{fold}_{v}"].items() if k != "c_k"}), flush=True)
    json.dump(out, open(OUTD / ("recal_" + "_".join(a.folds) + ".json"), "w"), indent=1)
