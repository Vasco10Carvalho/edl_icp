"""Cold-start KISS-ICP odometry on a frame block of a KITTI sequence with optional per-point weight multipliers.

--weights none | identity | lambda_v1 | lambda_v2 | table | model:<path>
Evaluates with the devkit-faithful scripts/eval_kitti.py logic (translation % | rotation deg/100m) on the block.
'none' calls the unmodified baseline registration; 'identity' calls the weighted one with m == 1 (flag-off check).
"""
import argparse, datetime, json, os, subprocess, sys, time
from pathlib import Path
import numpy as np, yaml
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from edl_icp.semantics import load_predicted_classes                                  # noqa: E402
from edl_icp import weighting as W                                                    # noqa: E402
from eval_kitti import kitti_rpe                                                      # noqa: E402

import sys as _sys; _sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src")); from edl_icp.paths import KITTI_ROOT
DATA = KITTI_ROOT


def build_weight_fn(spec, a):
    if spec.startswith("model:") and spec.endswith("@rn"):          # Phase 3 B-rn
        from edl_icp.model_io import ModelWeights
        return ModelWeights.load(spec[len("model:"):-len("@rn")], range_neutral=True)
    wf = _build_weight_fn(spec.split("@")[0], a)
    if "@rangeneutral" in spec:                    # DIAGNOSTIC: remove the range trend of the multiplier
        key = "table" if spec.startswith("table") else spec.split("@")[0].split("/")[-2].split("_")[1]
        means = np.array(yaml.safe_load(open(ROOT / "configs/rangeneutral_means.yaml"))[key]); inner = wf
        from edl_icp.sampling import RANGE_EDGES

        class _RN:
            needs_features = True
            def __call__(self, pre, source, cls_src, tree):
                rb = np.clip(np.searchsorted(RANGE_EDGES, np.linalg.norm(source, axis=1), side="right") - 1, 0, 4)
                return inner(pre, source, cls_src, tree) / means[rb]
        wf = _RN()
    if "@rref=pred" in spec:                       # sensitivity analysis, NOT the approved R_ref
        key = "table" if spec.startswith("table") else spec.split("@")[0].split("/")[-2].split("_")[1] if "C_k10" not in spec else "C"
        key = {"softmax": "A", "edl": "B"}.get(key, key)
        wf.R_ref = yaml.safe_load(open(ROOT / "configs/rref_pred_median.yaml"))[key]
    return wf


def _build_weight_fn(spec, a):
    if spec in ("none", "identity"):
        return None
    if spec == "lambda_v1":
        return W.LambdaWeights(W.LAMBDA_V1)
    if spec == "lambda_v2":
        return W.LambdaWeights(W.LAMBDA_V2)
    if spec.startswith("table"):
        z = np.load(ROOT / "data/table_T_seq00.npz")
        b = yaml.safe_load(open(ROOT / "configs/bins_seq00.yaml"))
        return W.TableWeights(z["P"], b["c_k_m"], b["R_ref_m2"])
    if spec.startswith("model:"):
        from edl_icp.model_io import ModelWeights
        return ModelWeights.load(spec.split(":", 1)[1])
    raise ValueError(spec)


def tracking_failures(gt, est, max_t=0.5, max_deg=5.0):
    """Per-frame increment error (camera frame): failure if |dt| > 0.5 m or |dtheta| > 5 deg, or non-finite."""
    inc = lambda P: np.linalg.inv(P[:-1]) @ P[1:]
    E = np.linalg.inv(inc(gt)) @ inc(est)
    t = np.linalg.norm(E[:, :3, 3], axis=1)
    ang = np.degrees(np.arccos(np.clip((np.trace(E[:, :3, :3], axis1=1, axis2=2) - 1) / 2, -1, 1)))
    bad = (t > max_t) | (ang > max_deg) | ~np.isfinite(t)
    return int(bad.sum()), float(np.nanmax(t)), float(np.nanmax(ang))


def run(args):
    from kiss_icp.config import load_config
    from kiss_icp.datasets import dataset_factory
    from kiss_icp.kiss_icp import KissICP
    from kiss_icp.pybind import kiss_icp_pybind as kp
    cfg = load_config(None)
    ds = dataset_factory(dataloader="kitti", data_dir=DATA, sequence=args.sequence)
    odo = KissICP(config=cfg)
    wf = build_weight_fn(args.weights, args)
    reg = odo.registration._registration
    maxr, minr = cfg.data.max_range, cfg.data.min_range
    n = args.end - args.start
    poses = np.zeros((n, 4, 4)); t_odo = np.zeros(n); t_w = np.zeros(n)
    mstats = []
    for k in range(n):
        i = args.start + k
        fr, ts = ds[i]
        t0 = time.perf_counter_ns()
        pre = odo.preprocessor.preprocess(fr, ts, odo.last_delta)
        source, frame_ds = odo.voxelize(pre)
        sigma = odo.adaptive_threshold.get_threshold()
        guess = odo.last_pose @ odo.last_delta
        if args.weights == "none":
            m = None
            new_pose = odo.registration.align_points_to_map(points=source, voxel_map=odo.local_map, initial_guess=guess,
                                                            max_correspondance_distance=3 * sigma, kernel=sigma)
        else:
            tw0 = time.perf_counter_ns()
            if wf is None:
                m = np.ones(len(source))
            else:
                rn = np.linalg.norm(fr, axis=1); keep = (rn < maxr) & (rn > minr)
                assert keep.sum() == len(pre)
                cls_pre = load_predicted_classes(DATA, args.sequence, i, args.semantic)[keep]
                tree = cKDTree(pre)
                _, sidx = tree.query(source, workers=-1)
                m = np.asarray(wf(pre, source, cls_pre[sidx], tree), dtype=np.float64)
            t_w[k] = (time.perf_counter_ns() - tw0) * 1e-9
            new_pose = reg._align_points_to_map_weighted(kp._Vector3dVector(source), odo.local_map._internal_map, guess,
                                                         3 * sigma, sigma, m)
            mstats.append((float(m.mean()), float(m.std()), float(m.min()), float(m.max())))
        t_odo[k] = (time.perf_counter_ns() - t0) * 1e-9
        odo.adaptive_threshold.update_model_deviation(np.linalg.inv(guess) @ new_pose)
        odo.local_map.update(frame_ds, new_pose)
        odo.last_delta = np.linalg.inv(odo.last_pose) @ new_pose
        odo.last_pose = new_pose
        poses[k] = new_pose
    Tr = np.eye(4); Tr[:3, :4] = ds.calibration["Tr"].reshape(3, 4)
    cam = Tr @ poses @ np.linalg.inv(Tr)
    gt = np.loadtxt(DATA / "poses" / f"{args.sequence}.txt").reshape(-1, 12)[args.start:args.end]
    G = np.tile(np.eye(4), (n, 1, 1)); G[:, :3, :] = gt.reshape(-1, 3, 4)
    t_err, r_err, nseg = kitti_rpe(G, cam)
    nfail, max_t, max_deg = tracking_failures(G, cam)
    out = ROOT / "experiments" / f"{os.environ.get('EDL_DATE') or format(datetime.date.today(), '%Y-%m-%d')}_{args.name}"
    out.mkdir(parents=True, exist_ok=True)
    np.savetxt(out / "poses_kitti.txt", cam[:, :3].reshape(-1, 12)); np.save(out / "times.npy", np.c_[t_odo, t_w])
    try:
        commit = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        commit = "unknown"
    ms = np.array(mstats) if mstats else np.zeros((1, 4))
    res = dict(name=args.name, weights=args.weights, sequence=args.sequence, start=args.start, end=args.end,
               trans_pct=float(t_err), rot_deg_per_100m=float(r_err), segments=int(nseg), tracking_failures=nfail,
               max_frame_trans_err_m=max_t, max_frame_rot_err_deg=max_deg, ms_per_frame_total=float(t_odo.mean() * 1e3),
               ms_per_frame_weights=float(t_w.mean() * 1e3), m_mean=float(ms[:, 0].mean()), m_std_mean=float(ms[:, 1].mean()),
               m_min=float(ms[:, 2].min()), m_max=float(ms[:, 3].max()), code_commit=commit, argv=sys.argv)
    (out / "metrics.json").write_text(json.dumps(res, indent=1))
    print(f"{args.name:34s} trans {t_err:.4f} % | rot {r_err:.4f} deg/100m | seg {nseg} | fail {nfail} | "
          f"{res['ms_per_frame_total']:.1f} ms/frame (weights {res['ms_per_frame_weights']:.1f}) | m mean {res['m_mean']:.3f} std {res['m_std_mean']:.3f}")
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sequence", default="00"); ap.add_argument("--start", type=int, required=True)
    ap.add_argument("--end", type=int, required=True); ap.add_argument("--weights", default="none")
    ap.add_argument("--name", required=True); ap.add_argument("--semantic", default="rangenet")
    run(ap.parse_args())
