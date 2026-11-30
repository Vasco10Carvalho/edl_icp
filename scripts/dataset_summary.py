"""Print a summary of the KITTI odometry/SemanticKITTI dataset layout (counts and sizes only)."""
import os, sys
from pathlib import Path
import numpy as np

import sys as _sys; _sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src")); from edl_icp.paths import KITTI_ROOT
D = KITTI_ROOT
rows = []
for s in sorted(os.listdir(D / "sequences")):
    sd = D / "sequences" / s
    vel = sorted(os.listdir(sd / "velodyne")) if (sd / "velodyne").is_dir() else []
    row = dict(seq=s, scans=len(vel))
    for lab in ["labels", "labels_salsanext", "labels_rangenet", "labels_lsk3dnet"]:
        try:
            row[lab] = len(os.listdir(sd / lab))
        except PermissionError:
            row[lab] = "DENIED"
        except FileNotFoundError:
            row[lab] = 0
    # consistency on a few frames: label bytes/4 == velodyne bytes/16 (sizes only, no content read)
    ok = True
    for f in vel[:: max(1, len(vel) // 5)]:
        st = f.replace(".bin", ".label")
        for lab in ["labels_rangenet"]:
            p = sd / lab / st
            if os.access(p, os.R_OK):
                ok &= (p.stat().st_size // 4) == (sd / "velodyne" / f).stat().st_size // 16
    row["rangenet_size_ok"] = ok
    pf = D / "poses" / f"{s}.txt"
    row["gt_poses"] = sum(1 for _ in open(pf)) if pf.exists() else None
    row["has_times"] = (sd / "times.txt").exists()
    rows.append(row)
hdr = list(rows[0].keys()); print(" | ".join(hdr))
for r in rows: print(" | ".join(str(r[h]) for h in hdr))
print("seqs with GT (poses/NN.txt):", [r["seq"] for r in rows if r["gt_poses"]])
# calib of seq 00: Tr only
for line in open(D / "sequences/00/calib.txt"):
    if line.startswith("Tr"): print("calib 00 Tr:", line.strip()[:120])
