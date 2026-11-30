"""Phase 4a step 0: evaluate SAVED SuMa++ trajectories with three evaluators.

  legacy : scripts/legacy/evaluate_suma_pure.py  (compute_relative_error: argmin distance, 0.8 length filter, mean of per-length means)
  repo   : SuMa++ repo scripts/evaluate_kitti_odometry.py (CLI, devkit-like, RAD_TO_DEG=57.3)
  devkit : scripts/eval_kitti.py (line-by-line port of the official devkit)
Output order everywhere: translation % | rotation deg/100m.
Usage: python scripts/p4a_eval_saved.py <label> <pose_dir_pattern with {seq}> [out_json]
"""
import importlib.util, json, os, subprocess, sys, tempfile, csv
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
import sys as _sys; _sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src")); from edl_icp.paths import KITTI_ROOT, get as get_path
GT = (KITTI_ROOT / "poses")
REPO_EVAL = Path(get_path("SUMA_REPO_EVAL", "/nonexistent/evaluate_kitti_odometry.py"))
SEQS = [f"{i:02d}" for i in range(11)]

def load_legacy():
    os.environ["HOME"] = tempfile.mkdtemp(prefix="p4a_home_", dir=str(ROOT / "experiments"))  # keep import side effects inside edl_icp
    spec = importlib.util.spec_from_file_location("legacy", ROOT / "scripts/legacy/evaluate_suma_pure.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m

def eval_legacy(m, gt, est):
    P, E = m.load_poses(gt), m.load_poses(est); n = min(len(P), len(E)); P, E = P[:n], E[:n]
    t, r = [], []
    for L in m.SEGMENT_LENGTHS:
        a, b = m.compute_relative_error(P, E, L)
        if a is not None: t.append(a); r.append(b)
    return float(np.mean(t)), float(np.mean(r))

def eval_devkit(gt, est):
    sys.path.insert(0, str(ROOT / "scripts")); import eval_kitti as k
    t, r, _ = k.kitti_rpe(k.load(gt), k.load(est)); return t, r

def eval_repo(pred_dir_map, outdir):
    # repo evaluator expects <pred-dir>/<seq>.txt: build a dir of symlinks
    d = Path(outdir) / "poses"; d.mkdir(parents=True, exist_ok=True)
    for s, p in pred_dir_map.items():
        l = d / f"{s}.txt"
        if l.is_symlink() or l.exists(): l.unlink()
        l.symlink_to(p)
    res = {}
    for s in pred_dir_map:
        od = Path(outdir) / f"eval_{s}"
        subprocess.run(["env", "-u", "PYTHONPATH", sys.executable, str(REPO_EVAL), "--gt-dir", str(GT), "--pred-dir", str(d),
                        "--out-dir", str(od), "--plot-dir", str(od / "plots"), "--seqs", s], capture_output=True, text=True, check=True)
        row = [r for r in csv.DictReader(open(od / "summary.csv")) if r.get("sequence") == s][0]
        res[s] = (float(row["reproduced_trans_pct"]), float(row["reproduced_rot_deg_per_100m"]))
    return res

if __name__ == "__main__":
    label, pat = sys.argv[1], sys.argv[2]
    out = Path(sys.argv[3] if len(sys.argv) > 3 else ROOT / f"experiments/p4a_saved_{label}"); out.mkdir(parents=True, exist_ok=True)
    mp = {s: Path(pat.format(seq=s)) for s in SEQS if Path(pat.format(seq=s)).exists()}
    leg = load_legacy(); rows = {}
    rp = eval_repo({s: str(p) for s, p in mp.items()}, out)
    for s, p in mp.items():
        rows[s] = {"legacy": eval_legacy(leg, GT / f"{s}.txt", p), "repo": rp[s], "devkit": eval_devkit(GT / f"{s}.txt", p)}
    json.dump(rows, open(out / "results.json", "w"), indent=1)
    print(f"# {label}  (translation % | rotation deg/100m)")
    print("| seq | legacy | repo | devkit |\n|---|---|---|---|")
    for s, r in rows.items():
        print(f"| {s} | " + " | ".join(f"{r[k][0]:.3f} \\| {r[k][1]:.3f}" for k in ("legacy", "repo", "devkit")) + " |")
    mean = {k: np.mean([r[k] for r in rows.values()], axis=0) for k in ("legacy", "repo", "devkit")}
    print(f"| **mean({len(rows)})** | " + " | ".join(f"{mean[k][0]:.4f} \\| {mean[k][1]:.4f}" for k in mean) + " |")
