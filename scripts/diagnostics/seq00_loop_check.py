"""Seq 00: are the loop-closure constraints that SuMa++ accepted (first at timestamp 1362) geometrically right?
Reads the pre-optimisation pose-graph dump written at timestamp 1368 (SUMA_PGO_DUMP_DIR), takes the loop edges (|from-to| > 1) and compares their relative
transform (measurement) with the GT relative transform between the same two frames (velodyne frame, GT poses + Tr). Both measurement conventions are tested
against the odometry edges (from=k-1,to=k) first, to fix the convention. Output: experiments/diag_seq04_seq00/seq00/loop_edges_vs_gt.csv + printed summary."""
import sys, re
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / "scripts")); import eval_kitti as K
import sys as _sys; _sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src")); from edl_icp.paths import KITTI_ROOT, WORK_DIR
DS = KITTI_ROOT; GT = K.load(DS / "poses/00.txt")
Tr = np.eye(4); Tr[:3, :] = np.array([float(x) for x in [l for l in open(DS / "sequences/00/calib.txt") if l.startswith("Tr:")][0].split()[1:]]).reshape(3, 4)
Tv = np.stack([np.linalg.inv(Tr) @ g @ Tr for g in GT])
f = sorted((WORK_DIR / "diag00/pgo_dump").glob("posegraph_preopt_*.txt"), key=lambda p: int(re.findall(r"\d+", p.name)[-1]))[0]
print("dump:", f.name)
E = []
for l in open(f):
    if l.startswith("EDGE "):
        t = l.split(); E.append((int(t[1]), int(t[2]), np.array(t[3:19], float).reshape(4, 4)))
def err(M, a, b, conv):
    rel = np.linalg.inv(Tv[a]) @ Tv[b]; rel = rel if conv == "a_to_b" else np.linalg.inv(rel)
    D = np.linalg.inv(M) @ rel; return np.linalg.norm(D[:3, 3]), np.degrees(np.arccos(np.clip((np.trace(D[:3, :3]) - 1) / 2, -1, 1)))
odo = [e for e in E if abs(e[0] - e[1]) == 1][:200]
for conv in ("a_to_b", "b_to_a"):
    r = np.array([err(M, a, b, conv) for a, b, M in odo]); print(f"convention {conv}: odometry edges mean err {r[:,0].mean():.3f} m, {r[:,1].mean():.3f} deg")
conv = min(("a_to_b", "b_to_a"), key=lambda c: np.mean([err(M, a, b, c)[0] for a, b, M in odo]))
loops = [e for e in E if abs(e[0] - e[1]) > 1]
print(f"convention {conv}; {len(loops)} loop edges")
rows = []
for a, b, M in loops:
    te, re_ = err(M, a, b, conv); gd = np.linalg.norm(Tv[a][:3, 3] - Tv[b][:3, 3]); hd = np.degrees(np.arccos(np.clip(Tv[a][:3, 0] @ Tv[b][:3, 0], -1, 1)))
    rows.append((a, b, gd, hd, np.linalg.norm(M[:3, 3]), te, re_))
with open(ROOT / "experiments/diag_seq04_seq00/seq00/loop_edges_vs_gt.csv", "w") as o:
    o.write("from,to,gt_distance_m,gt_heading_diff_deg,edge_translation_norm_m,edge_vs_gt_trans_err_m,edge_vs_gt_rot_err_deg\n")
    for r in rows: o.write(",".join(f"{x:.3f}" if isinstance(x, float) else str(x) for x in r) + "\n")
for r in rows: print("from %d to %d | GT dist %.1f m, heading diff %.0f deg | edge |t|=%.1f m | edge-vs-GT error: %.1f m, %.1f deg" % r)
