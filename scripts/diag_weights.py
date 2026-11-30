"""Where do the learned/table multipliers put the weight? m_i by range bin and class on the TEST block (no ICP, stored points)."""
import sys
from pathlib import Path
import numpy as np, torch, yaml
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
from edl_icp.dataset import load_split
from edl_icp.model_io import PointNet, raw_to_input, Density, multiplier
from edl_icp.semantics import CLASS_NAMES
from edl_icp.sampling import RANGE_EDGES
d = load_split(ROOT / "data/phase1_kiss_seq00", ROOT / "configs/splits_seq00.yaml", "test", ["feat", "cls", "tgt", "xyz"])
out = {}
for name, path in [("A", "experiments/2026-11-23_A_softmax/model.pt"), ("B", "experiments/2026-11-23_B_edl/model.pt")]:
    c = torch.load(ROOT / path, weights_only=False); net = PointNet(c["kind"]); net.load_state_dict(c["state"]); net.eval()
    X = torch.from_numpy(raw_to_input(d["feat"], d["cls"], c["stats"])); ck = torch.tensor(c["ck"]); dens = Density(**c["density"]) if c["density"] else None
    with torch.no_grad():
        z, h = net(X, with_latent=True); m, _ = multiplier(net, z, h, ck, c["R_ref"], tuple(c["clip"]), density=dens, mode=c["mode"])
    out[name] = m.numpy()
m = out["A"]; rng = d["feat"][:, 0]; rb = np.clip(np.searchsorted(RANGE_EDGES, rng, side="right") - 1, 0, 4)
print("mean m (A) by range bin:", [round(float(m[rb == b].mean()), 2) for b in range(5)], "| share of points", [round(float((rb == b).mean()), 2) for b in range(5)])
tot = m.sum(); print("share of TOTAL weight by range bin (A):", [round(float(m[rb == b].sum() / tot), 2) for b in range(5)], "(uniform m=1 would be the point share)")
print("fraction at clip floor 0.25 / ceiling 1.75 (A):", round(float((m <= 0.2501).mean()), 3), round(float((m >= 1.7499).mean()), 3))
print("mean m (A) by class:", {CLASS_NAMES[k]: round(float(m[d['cls'] == k].mean()), 2) for k in [9, 11, 13, 15, 17, 14, 16, 18, 1] if (d['cls'] == k).any()})
ground = np.isin(d["cls"], [9, 10, 11, 12, 17]); print("share of total weight on ground classes (road/parking/sidewalk/other-ground/terrain): A %.2f | uniform %.2f" % (m[ground].sum() / tot, ground.mean()))
mb = out["B"]; print("B vs A multiplier correlation %.3f ; B mean %.3f std %.3f" % (np.corrcoef(m, mb)[0, 1], mb.mean(), mb.std()))
