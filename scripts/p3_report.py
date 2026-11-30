"""Phase 3 final tables: per-sequence KITTI trans % | rot deg/100m for every variant, means, criterion verdict, yaw bias, timing.
Usage: p3_report.py <date>.  Writes docs/reports/fase3_results.json and prints markdown tables."""
import json, sys
from pathlib import Path
import numpy as np, yaml
from scipy.spatial.transform import Rotation as Rot
ROOT = Path(__file__).resolve().parents[1]
import sys as _sys; _sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src")); from edl_icp.paths import KITTI_ROOT
DATA = KITTI_ROOT
D = sys.argv[1]; cfg = yaml.safe_load(open(ROOT / "configs/phase3.yaml"))
SEQS = [f"{i:02d}" for i in range(11)]; VAR = ["base", "L", "A", "B", "Brn"]; MAXWORSE = cfg["criterion"]["max_sequences_rot_worse_than_baseline"]
M = {v: {} for v in VAR}; Y = {v: {} for v in VAR}
inc = lambda P: np.linalg.inv(P[:-1]) @ P[1:]
for v in VAR:
    for s in SEQS:
        p = ROOT / "experiments" / f"{D}_p3_{v}_{s}"
        if not (p / "metrics.json").exists(): continue
        m = json.load(open(p / "metrics.json")); M[v][s] = m
        gt = np.loadtxt(DATA / "poses" / f"{s}.txt").reshape(-1, 12); G = np.tile(np.eye(4), (len(gt), 1, 1)); G[:, :3, :] = gt.reshape(-1, 3, 4)
        a = np.loadtxt(p / "poses_kitti.txt").reshape(-1, 12); Q = np.tile(np.eye(4), (len(a), 1, 1)); Q[:, :3, :] = a.reshape(-1, 3, 4)
        E = np.linalg.inv(inc(G)) @ inc(Q); yaw = np.degrees(Rot.from_matrix(E[:, :3, :3]).as_rotvec()[:, 1])   # camera y = yaw
        Y[v][s] = dict(cum=float(yaw.sum()), bias=float(yaw.mean()), std=float(yaw.std()))
diag = json.load(open(ROOT / "docs/reports/fase3_diag_net.json")) if (ROOT / "docs/reports/fase3_diag_net.json").exists() else {}
res = dict(date=D, per_seq={v: {s: dict(trans=M[v][s]["trans_pct"], rot=M[v][s]["rot_deg_per_100m"], fail=M[v][s]["tracking_failures"],
                                         ms=M[v][s]["ms_per_frame_total"], yaw_cum=Y[v][s]["cum"], yaw_std=Y[v][s]["std"]) for s in M[v]} for v in VAR})
print("| seq | " + " | ".join(VAR) + " |"); print("|---|" + "---|" * len(VAR))
for s in SEQS:
    print(f"| {s} | " + " | ".join((f"{M[v][s]['trans_pct']:.3f} \\| {M[v][s]['rot_deg_per_100m']:.3f}" if s in M[v] else "-") for v in VAR) + " |")
full = all(len(M[v]) == 11 for v in VAR); res["complete"] = full; res["summary"] = {}
for v in VAR:
    if len(M[v]) < 11: continue
    t = np.array([M[v][s]["trans_pct"] for s in SEQS]); r = np.array([M[v][s]["rot_deg_per_100m"] for s in SEQS])
    tb = np.array([M["base"][s]["trans_pct"] for s in SEQS]); rb = np.array([M["base"][s]["rot_deg_per_100m"] for s in SEQS])
    d = dict(mean_trans=float(t.mean()), mean_rot=float(r.mean()), rot_worse=int((r > rb).sum()), trans_worse=int((t > tb).sum()),
             rot_worse_seqs=[s for s, x, y in zip(SEQS, r, rb) if x > y], trans_worse_seqs=[s for s, x, y in zip(SEQS, t, tb) if x > y],
             fails=int(sum(M[v][s]["tracking_failures"] for s in SEQS)), ms=float(np.mean([M[v][s]["ms_per_frame_total"] for s in SEQS])),
             mean_rot_rel=float((r / rb).mean() - 1), mean_trans_rel=float((t / tb).mean() - 1))
    if v != "base":
        d["passes"] = bool(d["mean_trans"] < res["summary"]["base"]["mean_trans"] and d["mean_rot"] < res["summary"]["base"]["mean_rot"] and d["rot_worse"] <= MAXWORSE)
    res["summary"][v] = d
    print(f"{v:5s} mean trans {d['mean_trans']:.4f} rot {d['mean_rot']:.4f} | rot worse on {d['rot_worse']}/11 {d['rot_worse_seqs']} | trans worse on {d['trans_worse']}/11 | fails {d['fails']} | {d['ms']:.1f} ms/frame" + ("" if v == "base" else f" | PASS={d['passes']}"))
print("\nyaw cumulative bias [deg] (sum of signed per-frame yaw-increment error) and lever-arm ratio")
for s in SEQS:
    print(f"{s} " + " ".join(f"{v}:{Y[v][s]['cum']:+7.2f}" for v in VAR if s in Y[v]) + "   lever " + " ".join(f"{k}:{diag[s][k]['lever_ratio']:.3f}" for k in ["L", "A", "B", "Brn"]) if s in diag else f"{s}")
res["yaw"] = Y; res["diag_net"] = diag
(ROOT / "docs/reports/fase3_results.json").write_text(json.dumps(res, indent=1))
