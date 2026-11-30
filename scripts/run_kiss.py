"""Run KISS-ICP (project copy) on a KITTI odometry sequence and write an experiment dir.

Usage: python scripts/run_kiss.py --sequence 00 --name baseline_kiss_seq00 [--config cfg.yaml]
Writes experiments/<date>_<name>/{poses_kitti.txt, times.npy, config.json, meta.json}.
Poses are saved in the KITTI camera frame (Tr @ P_lidar @ inv(Tr)), devkit-compatible.
"""
import argparse, datetime, json, subprocess, sys, time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
import sys as _sys; _sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src")); from edl_icp.paths import KITTI_ROOT
DATA = KITTI_ROOT


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sequence", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--config", default=None)
    ap.add_argument("--n-scans", type=int, default=-1)
    ap.add_argument("--data-dir", default=str(DATA))
    ap.add_argument("--out-root", default=str(ROOT / "experiments"))
    a = ap.parse_args()

    from kiss_icp.config import load_config
    from kiss_icp.datasets import dataset_factory
    from kiss_icp.kiss_icp import KissICP

    cfg = load_config(Path(a.config) if a.config else None)
    ds = dataset_factory(dataloader="kitti", data_dir=Path(a.data_dir), sequence=a.sequence)
    n = len(ds) if a.n_scans < 0 else min(a.n_scans, len(ds))
    odo = KissICP(config=cfg)
    poses = np.zeros((n, 4, 4)); times = np.zeros(n)
    for i in range(n):
        frame, ts = ds[i]
        t0 = time.perf_counter_ns()
        odo.register_frame(frame, ts)
        times[i] = (time.perf_counter_ns() - t0) * 1e-9
        poses[i] = odo.last_pose
    Tr = np.eye(4); Tr[:3, :4] = ds.calibration["Tr"].reshape(3, 4)
    poses_cam = Tr @ poses @ np.linalg.inv(Tr)

    out = Path(a.out_root) / f"{datetime.date.today():%Y-%m-%d}_{a.name}"
    out.mkdir(parents=True, exist_ok=True)
    np.savetxt(out / "poses_kitti.txt", poses_cam[:, :3].reshape(-1, 12))
    np.save(out / "times.npy", times)
    (out / "config.json").write_text(cfg.model_dump_json(indent=2))
    try:
        commit = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        commit = "unknown"
    (out / "meta.json").write_text(json.dumps(dict(
        sequence=a.sequence, n_scans=n, code_commit=commit, argv=sys.argv,
        mean_ms_per_frame=float(times.mean() * 1e3)), indent=2))
    print(f"done {a.name}: {n} frames, {times.mean()*1e3:.1f} ms/frame -> {out}")


if __name__ == "__main__":
    main()
