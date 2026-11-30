"""Phase 4 point 2: turn the SuMa++ residual dumps (SurfelMapping::p4DumpResiduals) into training data.
Per dumped frame k: keep pixels that are inliers at the GT reference increment (flags&2), drop frames whose estimated increment is far from the
GT reference (tracking lost / corrupted map: |dt|>0.3 m or |dR|>1 deg), match each pixel's raw xyz to the raw scan point, compute the Phase 3
features on the FULL raw scan (kNN k=20, r=0.5), class = RangeNet label used online (LUT to the 20 classes). Target = |point-to-plane residual| at
the reference pose (label only, GT never an input). Also stores the residual at the estimated pose (for the noise floor).
Usage: python scripts/p4_build_dataset.py [--max-per-frame 8000] [--workers 6] [seq ...]  ->  /home/antonio/edl_icp_local/p4_data/<seq>.npz
"""
import argparse, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
from edl_icp.features import point_features     # noqa: E402
from edl_icp.semantics import _LUT                # noqa: E402
DATA = Path("/home/antonio/workspace/partilha_remota/datasets/kitti_odometry/dataset")
DUMP = Path("/home/antonio/edl_icp_local/icp_dump"); REF = Path("/home/antonio/edl_icp_local/ref_incr"); OUT = Path("/home/antonio/edl_icp_local/p4_data")
REC = np.dtype([("xyz", "<f4", 3), ("rr", "<f4"), ("dr", "<f4"), ("cr", "<f4"), ("re", "<f4"), ("de", "<f4"), ("ce", "<f4"), ("flags", "u1"), ("label", "u1"), ("pad", "<u2")])

def build(args):
    seq, maxpf = args
    d = DUMP / seq; ref = np.fromfile(REF / f"{seq}.f64").reshape(-1, 4, 4); inc = {}
    for l in open(d / "incr.txt"):
        t = l.split(); inc[int(t[0])] = np.array(t[1:], float).reshape(4, 4)
    rng = np.random.default_rng(0); P = {k: [] for k in ["feat", "cls", "tgt", "res_est", "frame", "valid_est"]}; kept = skipped = 0
    for f in sorted(d.glob("*.icp")):
        k = int(f.stem)
        if k not in inc: continue
        E = np.linalg.inv(ref[k]) @ inc[k]
        if np.linalg.norm(E[:3, 3]) > 0.3 or np.degrees(np.arccos(np.clip((np.trace(E[:3, :3]) - 1) / 2, -1, 1))) > 1.0:
            skipped += 1; continue
        a = np.fromfile(f, dtype=REC); a = a[(a["flags"] & 2) > 0]
        if len(a) == 0: continue
        if len(a) > maxpf: a = a[rng.choice(len(a), maxpf, replace=False)]
        scan = np.fromfile(DATA / "sequences" / seq / "velodyne" / f"{k:06d}.bin", dtype=np.float32).reshape(-1, 4)[:, :3].astype(np.float64)
        tree = cKDTree(scan); dist, idx = tree.query(a["xyz"].astype(np.float64), workers=1)
        ok = dist < 1e-4
        if ok.sum() < 0.99 * len(a): raise RuntimeError(f"{seq} {k}: only {ok.mean():.3f} of pixels matched to raw points")
        a, idx = a[ok], idx[ok]
        P["feat"].append(point_features(scan, scan[idx], tree, k=20, radius=0.5, workers=1).astype(np.float32)); P["cls"].append(_LUT[a["label"].astype(np.uint16)])
        P["tgt"].append(np.abs(a["rr"])); P["res_est"].append(np.abs(a["re"])); P["valid_est"].append((a["flags"] & 8) > 0)
        P["frame"].append(np.full(len(a), k, np.int32)); kept += 1
    np.savez(OUT / f"{seq}.npz", **{k: np.concatenate(v) for k, v in P.items()})
    return seq, kept, skipped, sum(len(x) for x in P["tgt"])

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("seqs", nargs="*", default=[f"{i:02d}" for i in range(11)])
    ap.add_argument("--max-per-frame", type=int, default=8000); ap.add_argument("--workers", type=int, default=6); a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    with Pool(a.workers) as p:
        for r in p.imap_unordered(build, [(s, a.max_per_frame) for s in a.seqs]): print("seq %s frames kept %d skipped %d points %d" % r, flush=True)
