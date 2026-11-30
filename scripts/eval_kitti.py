"""KITTI odometry RPE, a line-by-line port of the official devkit (evaluate_odometry.cpp).

Usage: python scripts/eval_kitti.py <gt_cam_poses.txt> <est_cam_poses.txt>
Convention (devkit): E = inv(est_delta) @ gt_delta ; segment lengths 100..800 m ; step 10 frames;
translation error / len -> %, rotation error / len -> deg/100 m. Mean over ALL segments.
Output order is ALWAYS: translation [%]  |  rotation [deg/100m].
"""
import sys
import numpy as np

LENGTHS = [100, 200, 300, 400, 500, 600, 700, 800]


def load(path):
    a = np.loadtxt(path).reshape(-1, 12)
    T = np.tile(np.eye(4), (len(a), 1, 1)); T[:, :3, :] = a.reshape(-1, 3, 4)
    return T


def kitti_rpe(gt, est, step=10):
    n = min(len(gt), len(est)); gt, est = gt[:n], est[:n]
    d = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(gt[:, :3, 3], axis=0), axis=1))]
    t_errs, r_errs = [], []
    for first in range(0, n, step):
        for L in LENGTHS:
            idx = np.nonzero(d[first:] > d[first] + L)[0]
            if len(idx) == 0:
                continue
            last = first + idx[0]
            dg = np.linalg.inv(gt[first]) @ gt[last]
            de = np.linalg.inv(est[first]) @ est[last]
            E = np.linalg.inv(de) @ dg
            c = np.clip(0.5 * (np.trace(E[:3, :3]) - 1.0), -1.0, 1.0)
            r_errs.append(np.arccos(c) / L); t_errs.append(np.linalg.norm(E[:3, 3]) / L)
    return 100.0 * np.mean(t_errs), np.degrees(np.mean(r_errs)) * 100.0, len(t_errs)


if __name__ == "__main__":
    t, r, k = kitti_rpe(load(sys.argv[1]), load(sys.argv[2]))
    print(f"segments={k}  translation={t:.4f} %  |  rotation={r:.4f} deg/100m")
