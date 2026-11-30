"""Why does per-point weighting degrade rotation on the test block?
(a) Point-to-point information: translation info = sum(w) * I (isotropic); rotation info (translation marginalised) =
    weighted inertia tensor about the weighted centroid; yaw info I_zz = sum w rho^2. Effective yaw lever arm
    L = sqrt(I_zz / sum w). Compare m=1 (baseline GM weights) with each multiplier on stored test/val correspondences.
(b) Per-frame yaw increment error (signed bias, std) of the actual odometry runs vs GT."""
import sys
from pathlib import Path
import numpy as np, torch, yaml
from scipy.spatial.transform import Rotation as Rot
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
from edl_icp.dataset import load_split
from edl_icp.model_io import PointNet, raw_to_input, Density, multiplier
from edl_icp.kabsch import gm_weights
from edl_icp.weighting import TableWeights, table_key
import sys as _sys; _sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src")); from edl_icp.paths import KITTI_ROOT
DATA = KITTI_ROOT
bins = yaml.safe_load(open(ROOT / "configs/bins_seq00.yaml")); ckk = np.array(bins["c_k_m"])
P = np.load(ROOT / "data/table_T_seq00.npz")["P"]; Rcell = P @ ckk ** 2
D = "2026-11-23"
MODELS = {"A": f"experiments/{D}_A_softmax/model.pt", "B": f"experiments/{D}_B_edl/model.pt", "C": f"experiments/{D}_C_k10/model.pt"}

def mult(name, d):
    if name == "T":
        kf, _ = table_key(d["feat"], d["cls"]); return np.clip(bins["R_ref_m2"] / (Rcell[kf] + 1e-6), .25, 1.75)
    c = torch.load(ROOT / MODELS[name], weights_only=False); net = PointNet(c["kind"]); net.load_state_dict(c["state"]); net.eval()
    X = torch.from_numpy(raw_to_input(d["feat"], d["cls"], c["stats"])); dens = Density(**c["density"]) if c["density"] else None
    with torch.no_grad():
        z, h = net(X, with_latent=True); m, _ = multiplier(net, z, h, torch.tensor(c["ck"]), c["R_ref"], tuple(c["clip"]), density=dens, mode=c["mode"])
    return m.numpy().astype(np.float64)

for split in ["val", "test"]:
    d = load_split(ROOT / "data/phase1_kiss_seq00", ROOT / "configs/splits_seq00.yaml", split, ["frame", "xyz", "feat", "cls", "tgt"])
    F = d["_frames"]; off = np.r_[np.searchsorted(d["frame"], F["frame_id"]), len(d["frame"])]
    ms = {n: mult(n, d) for n in ["T", "A", "B", "C"]}
    res = {n: [] for n in ["1", "T", "A", "B", "C"]}; tot = {n: [] for n in res}
    for j in range(len(F["frame_id"])):
        s = slice(off[j], off[j + 1]); xyz = d["xyz"][s].astype(np.float64); tg = d["tgt"][s, 2].astype(np.float64)
        v = np.isfinite(tg).all(1); Ts = F["T_iter"][j, 2]; sT = xyz @ Ts[:3, :3].T + Ts[:3, 3]
        w0 = gm_weights(torch.from_numpy(sT[v]), torch.from_numpy(tg[v]), float(F["sigma"][j])).numpy(); x = xyz[v]
        for n in res:
            w = w0 * (1.0 if n == "1" else ms[n][s][v]); sw = w.sum(); c = (w[:, None] * x).sum(0) / sw
            r = x - c; Izz = (w * (r[:, 0] ** 2 + r[:, 1] ** 2)).sum(); res[n].append(np.sqrt(Izz / sw)); tot[n].append(sw)
    print(f"== {split}: effective yaw lever arm L=sqrt(I_zz/sum w) [m], mean over frames; ratio to baseline GM weights")
    b = np.array(res["1"])
    for n in res:
        a = np.array(res[n]); print(f"  {n:2s} L = {a.mean():6.2f} m  ratio {np.mean(a / b):.3f}  (min {np.min(a / b):.2f}) | rotation var ~ 1/(sum w L^2): relative info vs baseline {np.mean((a / b) ** 2 * (np.array(tot[n]) / np.array(tot['1']))):.3f} (per unit total weight: {np.mean((a / b) ** 2):.3f})")

# (b) yaw increment error from the odometry runs (camera frame: yaw = rotation about y)
print("== per-frame yaw increment error vs GT (deg/frame): bias (mean signed) / std / cumulative over block")
for blk, (s, e) in {"val": (3159, 3825), "test": (3875, 4541)}.items():
    gt = np.loadtxt(DATA / "poses/00.txt").reshape(-1, 12)[s:e]; G = np.tile(np.eye(4), (e - s, 1, 1)); G[:, :3, :] = gt.reshape(-1, 3, 4)
    for w in ["none", "table", "lambda_v2", "A", "B", "C"]:
        f = sorted((ROOT / "experiments").glob(f"*_{blk}_{w}/poses_kitti.txt"))
        if not f: continue
        a = np.loadtxt(f[-1]).reshape(-1, 12); Pm = np.tile(np.eye(4), (len(a), 1, 1)); Pm[:, :3, :] = a.reshape(-1, 3, 4)
        inc = lambda Q: np.linalg.inv(Q[:-1]) @ Q[1:]
        E = np.linalg.inv(inc(G)) @ inc(Pm); rv = Rot.from_matrix(E[:, :3, :3]).as_rotvec()
        yaw = np.degrees(rv[:, 1]); print(f"  {blk:4s} {w:10s} bias {yaw.mean():+.5f}  std {yaw.std():.4f}  cumulative {yaw.sum():+.3f} deg over {len(yaw)} frames")
