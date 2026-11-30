"""Phase 4 point 2: reference increments T_ref(k) = inv(G_{k-1}) G_k (lidar frame, GT) for every sequence, float64 N x 16 row-major.
Read by the instrumented SuMa++ (SUMA_REF_INCR_FILE). GT is used only to build labels, never as input."""
import sys
from pathlib import Path
import numpy as np
from kiss_icp.datasets import dataset_factory
DATA = Path("/home/antonio/workspace/partilha_remota/datasets/kitti_odometry/dataset")
OUT = Path("/home/antonio/edl_icp_local/ref_incr"); OUT.mkdir(parents=True, exist_ok=True)
for seq in sys.argv[1:] or [f"{i:02d}" for i in range(11)]:
    G = np.asarray(dataset_factory(dataloader="kitti", data_dir=DATA, sequence=seq).gt_poses)
    T = np.zeros((len(G), 4, 4)); T[0] = np.eye(4)
    for k in range(1, len(G)): T[k] = np.linalg.inv(G[k - 1]) @ G[k]
    T.reshape(len(G), 16).astype(np.float64).tofile(OUT / f"{seq}.f64"); print(seq, len(G), np.linalg.norm(T[1:, :3, 3], axis=1).mean())
