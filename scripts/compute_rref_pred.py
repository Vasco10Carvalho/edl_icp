"""Sensitivity analysis (NOT the approved spec): median of the PREDICTED risk R on the TRAIN set for each model/table, i.e. the
R_ref that would map the typical predicted point to m = 1. Writes configs/rref_pred_median.yaml."""
import sys
from pathlib import Path
import numpy as np, torch, yaml
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
from edl_icp.dataset import load_split
from edl_icp.sampling import stratified_mask
from edl_icp.model_io import PointNet, raw_to_input
from edl_icp.weighting import table_key

bins = yaml.safe_load(open(ROOT / "configs/bins_seq00.yaml")); ck = np.array(bins["c_k_m"])
tr = load_split(ROOT / "data/phase1_kiss_seq00", ROOT / "configs/splits_seq00.yaml", "train", ["feat", "cls", "d_plane", "valid"])
ok = tr["valid"] & np.isfinite(tr["d_plane"]); keep = ok & stratified_mask(tr["cls"], tr["feat"][:, 0], 60000, seed=0)
res = {}
P = np.load(ROOT / "data/table_T_seq00.npz")["P"]; kf, _ = table_key(tr["feat"][ok], tr["cls"][ok]); res["table"] = float(np.median((P @ ck ** 2)[kf]))
for name, p in [("A", "experiments/2026-11-23_A_softmax/model.pt"), ("B", "experiments/2026-11-23_B_edl/model.pt"), ("C", "experiments/2026-11-23_C_k10/model.pt")]:
    c = torch.load(ROOT / p, weights_only=False); net = PointNet(c["kind"]); net.load_state_dict(c["state"]); net.eval()
    X = torch.from_numpy(raw_to_input(tr["feat"][ok], tr["cls"][ok], c["stats"]))
    with torch.no_grad():
        R = torch.cat([net.probs_alpha(net(X[i:i + 65536]))[0] @ torch.tensor(c["ck"], dtype=torch.float32) ** 2 for i in range(0, len(X), 65536)]).numpy()
    res[name] = float(np.median(R))
res["approved_R_ref_ideal_median"] = bins["R_ref_m2"]
print(res); yaml.safe_dump(res, open(ROOT / "configs/rref_pred_median.yaml", "w"))
