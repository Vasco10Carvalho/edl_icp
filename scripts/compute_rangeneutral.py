"""DIAGNOSTIC (not a proposed method): mean multiplier per range bin on TRAIN, to build a range-neutralised variant m/E[m|range]
that keeps the class/curvature information but removes the range trend. Writes configs/rangeneutral_means.yaml."""
import sys
from pathlib import Path
import numpy as np, torch, yaml
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
from edl_icp.dataset import load_split
from edl_icp.model_io import PointNet, raw_to_input, Density, multiplier
from edl_icp.sampling import RANGE_EDGES
from edl_icp.weighting import table_key
bins = yaml.safe_load(open(ROOT / "configs/bins_seq00.yaml")); ckk = np.array(bins["c_k_m"])
tr = load_split(ROOT / "data/phase1_kiss_seq00", ROOT / "configs/splits_seq00.yaml", "train", ["feat", "cls"])
rb = np.clip(np.searchsorted(RANGE_EDGES, tr["feat"][:, 0], side="right") - 1, 0, 4); res = {}
P = np.load(ROOT / "data/table_T_seq00.npz")["P"]; kf, _ = table_key(tr["feat"], tr["cls"]); m = np.clip(bins["R_ref_m2"] / ((P @ ckk ** 2)[kf] + 1e-6), .25, 1.75)
res["table"] = [float(m[rb == b].mean()) for b in range(5)]
for n, p in [("A", "experiments/2026-11-23_A_softmax/model.pt"), ("C", "experiments/2026-11-23_C_k10/model.pt")]:
    c = torch.load(ROOT / p, weights_only=False); net = PointNet(c["kind"]); net.load_state_dict(c["state"]); net.eval()
    X = torch.from_numpy(raw_to_input(tr["feat"], tr["cls"], c["stats"])); dens = Density(**c["density"]) if c["density"] else None; out = []
    with torch.no_grad():
        for i in range(0, len(X), 65536):
            z, h = net(X[i:i + 65536], with_latent=True); out.append(multiplier(net, z, h, torch.tensor(c["ck"]), c["R_ref"], tuple(c["clip"]), density=dens, mode=c["mode"])[0].numpy())
    m = np.concatenate(out); res[n] = [float(m[rb == b].mean()) for b in range(5)]
print(res); yaml.safe_dump(res, open(ROOT / "configs/rangeneutral_means.yaml", "w"))
