"""Phase 1 extraction: run KISS-ICP (baseline numerics) and dump per-point training data.

Per frame and per ICP `source` point (the points that actually enter the ICP):
  inputs  : features from the full scan + predicted class (RangeNet++/SalsaNext)      [no GT]
  corr    : closest map point + distance for 3 ICP iterations (first/middle/last)      [no GT]
  labels  : plane-distance etc. at the GT-consistent reference pose                     [GT, labels only]
Reference pose (map frame): T_ref_k = T_est_{k-1} @ inv(G_{k-1}) @ G_k  (GT *relative* motion applied to
the estimated previous pose, so it lives in the same, drifting, frame as the local map).
The estimate itself is the unmodified baseline (the dump only adds a read-only association pass).
"""
import argparse, datetime, json, subprocess, sys, time
from pathlib import Path
import numpy as np, yaml
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from edl_icp.features import point_features, plane_labels, FEATURE_NAMES            # noqa: E402
from edl_icp.semantics import load_predicted_classes                                 # noqa: E402

import sys as _sys; _sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src")); from edl_icp.paths import KITTI_ROOT
DATA = KITTI_ROOT
NAN44 = np.full((4, 4), np.nan)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--n-scans", type=int, default=-1)
    ap.add_argument("--part-size", type=int, default=500)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    seq = cfg["sequence"]

    from kiss_icp.config import load_config
    from kiss_icp.datasets import dataset_factory
    from kiss_icp.kiss_icp import KissICP
    from kiss_icp.pybind import kiss_icp_pybind as kp

    kcfg = load_config(Path(cfg["kiss_config"]) if cfg["kiss_config"] else None)
    ds = dataset_factory(dataloader="kitti", data_dir=DATA, sequence=seq)
    odo = KissICP(config=kcfg)
    G = ds.gt_poses                                   # lidar-frame GT, used ONLY for reference labels
    n = len(ds) if a.n_scans < 0 else min(a.n_scans, len(ds))
    out_dir = ROOT / "data" / (cfg["out_name"] + a.tag); out_dir.mkdir(parents=True, exist_ok=True)
    exp = ROOT / "experiments" / f"{datetime.date.today():%Y-%m-%d}_{cfg['out_name']}{a.tag}"
    exp.mkdir(parents=True, exist_ok=True)
    fk, lk = cfg["features"], cfg["labels"]
    maxr, minr = kcfg.data.max_range, kcfg.data.min_range

    poses = np.zeros((n, 4, 4)); times = np.zeros(n)
    buf, part = [], 0

    def flush():
        nonlocal buf, part
        if not buf:
            return
        cat = lambda k: np.concatenate([b[k] for b in buf], axis=0)
        sizes = np.array([len(b["cls"]) for b in buf])
        np.savez(out_dir / f"part_{part:04d}.npz", sizes=sizes,
                 **{k: cat(k) for k in ["frame", "xyz", "feat", "cls", "tgt", "cdist", "d_plane", "d_plane_est",
                                        "p2p", "curv", "planar", "rms", "n_nb", "valid"]},
                 **{k: np.stack([b[k] for b in buf]) for k in ["frame_id", "T_init", "T_est", "T_ref", "T_iter",
                                                                 "iter_ids", "n_iters", "sigma", "n_src"]})
        buf, part = [], part + 1

    for i in range(n):
        fr, ts = ds[i]
        cls_all = load_predicted_classes(DATA, seq, i, cfg["semantic_source"])
        assert len(cls_all) == len(fr)
        t0 = time.perf_counter_ns()
        # ---- identical to KissICP.register_frame up to the registration call
        pre = odo.preprocessor.preprocess(fr, ts, odo.last_delta)
        keep = (np.linalg.norm(fr, axis=1) < maxr) & (np.linalg.norm(fr, axis=1) > minr)
        assert keep.sum() == len(pre) and np.array_equal(fr[keep], pre), "preprocess/mask mismatch"
        cls_pre = cls_all[keep]
        source, frame_ds = odo.voxelize(pre)
        sigma = odo.adaptive_threshold.get_threshold()
        guess = odo.last_pose @ odo.last_delta
        map_pts = odo.local_map.point_cloud() if not odo.local_map.empty() else None
        new_pose, its = odo.registration._registration._align_points_to_map_dump(
            kp._Vector3dVector(source), odo.local_map._internal_map, guess, 3 * sigma, sigma)
        times[i] = (time.perf_counter_ns() - t0) * 1e-9
        prev_pose = odo.last_pose.copy()
        model_deviation = np.linalg.inv(guess) @ new_pose
        odo.adaptive_threshold.update_model_deviation(model_deviation)
        odo.local_map.update(frame_ds, new_pose)
        odo.last_delta = np.linalg.inv(odo.last_pose) @ new_pose
        odo.last_pose = new_pose
        poses[i] = new_pose
        # ---- extraction (not timed as odometry)
        if map_pts is not None and len(its) > 0:
            m = len(source)
            tree = cKDTree(pre)
            d0, sidx = tree.query(source, workers=-1)
            assert d0.max() < 1e-9, "source point not found in scan"
            feat = point_features(pre, source, tree, k=fk["knn"], radius=fk["density_radius"])
            cls = cls_pre[sidx]
            ids = sorted(set([0, len(its) // 2, len(its) - 1])); ids = (ids + [ids[-1]] * 3)[:3]
            tgt = np.stack([its[j][1] for j in ids], axis=1)             # (m,3,3)
            cdist = np.stack([its[j][2] for j in ids], axis=1)           # (m,3)
            T_iter = np.stack([its[j][0] for j in ids])
            map_tree = cKDTree(map_pts)
            T_ref = prev_pose @ np.linalg.inv(G[i - 1]) @ G[i]
            hom = np.c_[source, np.ones(m)]
            lab = plane_labels((hom @ T_ref.T)[:, :3], map_tree, map_pts, k=lk["k"], radius=lk["radius"],
                               min_nb=lk["min_neighbours"])
            lab_est = plane_labels((hom @ new_pose.T)[:, :3], map_tree, map_pts, k=lk["k"], radius=lk["radius"],
                                   min_nb=lk["min_neighbours"])
            buf.append(dict(frame=np.full(m, i, np.int32), xyz=source.astype(np.float32), feat=feat,
                            cls=cls.astype(np.uint8), tgt=tgt.astype(np.float32), cdist=cdist.astype(np.float32),
                            d_plane=lab["d_plane"], d_plane_est=lab_est["d_plane"], p2p=lab["p2p"],
                            curv=lab["curv"], planar=lab["planar"], rms=lab["rms"], n_nb=lab["n_nb"],
                            valid=lab["valid"], frame_id=np.int32(i), T_init=guess, T_est=new_pose, T_ref=T_ref,
                            T_iter=T_iter, iter_ids=np.array(ids, np.int32), n_iters=np.int32(len(its)),
                            sigma=np.float64(sigma), n_src=np.int32(m)))
        if len(buf) >= a.part_size:
            flush()
        if i % 200 == 0:
            print(f"frame {i}/{n}  src={len(source)}  iters={len(its)}", flush=True)
    flush()

    Tr = np.eye(4); Tr[:3, :4] = ds.calibration["Tr"].reshape(3, 4)
    np.savetxt(exp / "poses_kitti.txt", (Tr @ poses @ np.linalg.inv(Tr))[:, :3].reshape(-1, 12))
    np.save(exp / "times.npy", times)
    (exp / "config.yaml").write_text(open(a.config).read())
    try:
        commit = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        commit = "unknown"
    (exp / "meta.json").write_text(json.dumps(dict(code_commit=commit, argv=sys.argv, n_scans=n,
                                                   feature_names=FEATURE_NAMES, data_dir=str(out_dir),
                                                   mean_ms_odometry=float(times.mean() * 1e3)), indent=2))
    print("done", exp, out_dir)


if __name__ == "__main__":
    main()
