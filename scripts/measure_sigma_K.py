"""Re-measure sigma_t, sigma_r for K-frame windows with the Phase 1 method: median |t_est - t_ref| and median rotation
angle of inv(GT_rel) @ (chained baseline increments), over all TRAIN windows (stride 1). Writes configs/pose_loss.yaml."""
import sys
from pathlib import Path
import numpy as np, yaml
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
from edl_icp.dataset import load_split
from edl_icp.posewin import gt_lidar

d = load_split(ROOT / "data/phase1_kiss_seq00", ROOT / "configs/splits_seq00.yaml", "train", ["frame"])
F = d["_frames"]; ids = F["frame_id"]; pos = {int(f): j for j, f in enumerate(ids)}; G = gt_lidar("00")
P = lambda k: F["T_est"][pos[k]] if k in pos else np.eye(4)
out = {}
for K in [1, 5, 10, 20]:
    errs = []
    for a in sorted(pos):
        if a < 1 or any((a + i) not in pos for i in range(1, K + 1)): continue
        dT = np.linalg.inv(np.linalg.inv(G[a]) @ G[a + K]) @ (np.linalg.inv(P(a)) @ P(a + K))
        errs.append((np.linalg.norm(dT[:3, 3]), np.arccos(np.clip((np.trace(dT[:3, :3]) - 1) / 2, -1, 1))))
    e = np.array(errs)
    out[K] = dict(n=len(e), t_med=float(np.median(e[:, 0])), t_p90=float(np.percentile(e[:, 0], 90)), r_med=float(np.median(e[:, 1])), r_p90=float(np.percentile(e[:, 1], 90)))
    print(f"K={K:2d} windows {len(e)}  |dt| median {out[K]['t_med']*100:.2f} cm (P90 {out[K]['t_p90']*100:.2f})  |dtheta| median {np.degrees(out[K]['r_med']):.3f} deg (P90 {np.degrees(out[K]['r_p90']):.3f})")
yaml.safe_dump(dict(sigma_t_K1_m=out[1]["t_med"], sigma_r_K1_rad=out[1]["r_med"], sigma_t_K10_m=out[10]["t_med"], sigma_r_K10_rad=out[10]["r_med"],
                    huber_delta=1.5, K_main=10, note="median |dt|, |dtheta| of chained baseline solution vs GT over TRAIN windows (stride 1)", all=out),
               open(ROOT / "configs/pose_loss.yaml", "w"))
