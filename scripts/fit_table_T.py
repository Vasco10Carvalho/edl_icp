"""Fit control T (class x range x curvature lookup) on the TRAIN block of seq 00 and store data/table_T_seq00.npz.
Also (re)computes c_k as the RMS inside each bin, sqrt(E[e^2 | bin]), on train and writes it to configs/bins_seq00.yaml."""
import sys
from pathlib import Path
import numpy as np, yaml
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
from edl_icp.dataset import load_split
from edl_icp.weighting import fit_table

bp = ROOT / "configs/bins_seq00.yaml"; b = yaml.safe_load(open(bp)); edges = np.array(b["edges_m"])
d = load_split(ROOT / "data/phase1_kiss_seq00", ROOT / "configs/splits_seq00.yaml", "train")
ok = d["valid"] & np.isfinite(d["d_plane"]); e = d["d_plane"][ok].astype(np.float64); y = np.digitize(e, edges)
ck = np.array([np.sqrt(np.mean(e[y == k] ** 2)) for k in range(5)])      # RMS inside the bin (no truncation)
print("c_k (RMS in bin, uncapped) cm:", np.round(ck * 100, 3), "| previous:", np.round(np.array(b["c_k_m"]) * 100, 3))
Rtrue = ck[y] ** 2
b.update(c_k_m=[float(x) for x in ck], R_ref_m2=float(np.median(Rtrue)), R_ref_mean_m2=float(Rtrue.mean()),
         c_k_definition="sqrt(E[e^2 | bin]) on TRAIN, e = |plane distance| at the GT-consistent reference pose, no truncation")
yaml.safe_dump(b, open(bp, "w"))
P = fit_table(d["feat"][ok], d["cls"][ok], y)
np.savez(ROOT / "data/table_T_seq00.npz", P=P)
print("R_ref (median) m2:", b["R_ref_m2"], "-> rms cm", np.sqrt(b["R_ref_m2"]) * 100, "| table cells with data:", int((P != P[0]).any(1).sum()))
