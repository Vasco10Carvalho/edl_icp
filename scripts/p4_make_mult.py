"""Phase 4 step 4: OFFLINE per-point multipliers for SuMa++ (Phase 3 models A/B, seed 0, fold that excludes the sequence).

For every scan of a sequence: features from the FULL raw scan (all points, sensor frame), predicted class from RangeNet labels,
multiplier m_i = ModelWeights(...) exactly as in the KISS-ICP runs. Written as float32 x N in the order of the .bin points:
    <out>/<variant>/<seq>/<stem>.mult
SuMa++ reads it as a per-point vertex attribute, so the point that wins the z-buffer in the spherical projection carries its own
multiplier (alignment with the projection by construction). No GT is used. Usage:
    python scripts/p4_make_mult.py A|B --seqs 00 01 ... [--labels-dir DIR] [--workers 6] [--limit N]
"""
import argparse, glob, json, os, sys, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import sys as _sys; _sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src")); from edl_icp.paths import KITTI_ROOT, WORK_DIR
DATA = KITTI_ROOT
OUT = (WORK_DIR / "mult")
CKFMT = "experiments/2026-11-23_p3_{fold}_{variant}/model.pt"


def fold_of(seq):
    folds = yaml.safe_load(open(ROOT / "configs/phase3.yaml"))["folds"]
    return [f for f, ss in folds.items() if seq in ss][0]


def run_seq(args):
    variant, seq, labels_dir, limit, shard, nsh = args
    import torch
    torch.set_num_threads(1)
    from scipy.spatial import cKDTree
    from edl_icp.model_io import ModelWeights
    from edl_icp.semantics import _LUT
    ck = sorted(glob.glob(str(ROOT / CKFMT.format(fold=fold_of(seq), variant=variant))))[0]
    mw = ModelWeights.load(ck); torch.set_num_threads(1)
    outd = OUT / variant / seq; outd.mkdir(parents=True, exist_ok=True)
    scans = sorted((DATA / "sequences" / seq / "velodyne").glob("*.bin"))[: limit or None][shard::nsh]
    s_sum = s_n = 0.0; mn, mx = 9.0, 0.0; t0 = time.time()
    for k, f in enumerate(scans):
        o = outd / (f.stem + ".mult")
        if o.exists():
            continue
        pts = np.fromfile(f, dtype=np.float32).reshape(-1, 4)[:, :3].astype(np.float64)
        raw = np.fromfile(Path(labels_dir) / (f.stem + ".label"), dtype=np.uint32)
        assert len(raw) == len(pts), (seq, f.stem, len(raw), len(pts))
        cls = _LUT[(raw & 0xFFFF).astype(np.uint16)]
        tree = cKDTree(pts)
        m = mw(pts, pts, cls, tree).astype(np.float32)
        assert np.isfinite(m).all()
        tmp = str(o) + ".tmp"; m.tofile(tmp); os.replace(tmp, o)
        s_sum += float(m.sum()); s_n += len(m); mn = min(mn, float(m.min())); mx = max(mx, float(m.max()))
    info = dict(variant=variant, seq=seq, fold=fold_of(seq), ckpt=os.path.relpath(ck, ROOT), n_scans=len(scans),
                mean=s_sum / max(s_n, 1), min=mn, max=mx, labels_dir=str(labels_dir), seconds=time.time() - t0)
    json.dump(info, open(outd / ("manifest.json" if nsh == 1 else f"manifest_{shard}of{nsh}.json"), "w"))
    return info


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("variant", choices=["A", "B"]); ap.add_argument("--seqs", nargs="+", default=[f"{i:02d}" for i in range(11)])
    ap.add_argument("--labels-root", default=str(DATA / "sequences"), help="per-sequence label dir = <root>/<seq>/<labels-sub>")
    ap.add_argument("--labels-sub", default="labels_rangenet"); ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--shards", type=int, default=1, help="split each sequence by scan index %% shards (parallelism); same output files")
    ap.add_argument("--ckpt-fmt", default=CKFMT); ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args(); CKFMT = a.ckpt_fmt; OUT = Path(a.out)
    jobs = [(a.variant, s, str(Path(a.labels_root) / s / a.labels_sub) if a.labels_sub else str(Path(a.labels_root) / s), a.limit, k, a.shards)
            for s in a.seqs for k in range(a.shards)]
    with Pool(a.workers) as p:
        for info in p.imap_unordered(run_seq, jobs):
            print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in info.items()}), flush=True)
