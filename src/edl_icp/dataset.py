"""Loader for the Phase 1 extraction parts (data/<name>/part_*.npz)."""
from pathlib import Path
import numpy as np
import yaml

PER_POINT = ["frame", "xyz", "feat", "cls", "tgt", "cdist", "d_plane", "d_plane_est", "p2p", "curv",
             "planar", "rms", "n_nb", "valid"]
PER_FRAME = ["frame_id", "T_init", "T_est", "T_ref", "T_iter", "iter_ids", "n_iters", "sigma", "n_src"]


def load_split(root, split_cfg, split="train", keys=None):
    """Concatenate the parts restricted to the frames of `split` (a [start,end) range from the split yaml)."""
    s = yaml.safe_load(open(split_cfg))[split]
    keys = keys or PER_POINT
    out = {k: [] for k in keys}
    frames = {k: [] for k in PER_FRAME}
    for f in sorted(Path(root).glob("part_*.npz")):
        z = np.load(f)
        m = (z["frame"] >= s[0]) & (z["frame"] < s[1])
        for k in keys:
            out[k].append(z[k][m])
        fm = (z["frame_id"] >= s[0]) & (z["frame_id"] < s[1])
        for k in PER_FRAME:
            frames[k].append(z[k][fm])
    d = {k: np.concatenate(v) for k, v in out.items() if len(v)}
    d["_frames"] = {k: np.concatenate(v) for k, v in frames.items()}
    return d


def load_range(root, lo, hi, keys=None):
    """Like load_split but for an explicit frame range [lo, hi) (used by the Phase 3 per-sequence folds)."""
    keys = keys or PER_POINT
    out = {k: [] for k in keys}
    for f in sorted(Path(root).glob("part_*.npz")):
        z = np.load(f)
        m = (z["frame"] >= lo) & (z["frame"] < hi)
        if not m.any():
            continue
        for k in keys:
            out[k].append(z[k][m])
    return {k: np.concatenate(v) for k, v in out.items() if len(v)}
