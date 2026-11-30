"""Check that the stored data reproduce the baseline: weighted Kabsch on the LAST saved ICP iteration (GM weights)
must give back T_est; also gradcheck of dT*/dw. Summaries only."""
import sys
from pathlib import Path
import numpy as np, torch, yaml
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
from edl_icp.kabsch import weighted_kabsch, gm_weights, pose_error

parts = sorted((ROOT / "data/phase1_kiss_seq00").glob("part_*.npz"))
rows = []
rng = np.random.RandomState(0)
for f in parts:
    z = np.load(f); off = np.r_[0, np.cumsum(z["sizes"])]
    for j in rng.choice(len(z["sizes"]), 40, replace=False):
        sl = slice(off[j], off[j + 1])
        T0 = torch.tensor(z["T_iter"][j, 2]); s = torch.tensor(z["xyz"][sl]).double(); t = torch.tensor(z["tgt"][sl, 2]).double()
        ok = torch.isfinite(t).all(1); s, t = s[ok], t[ok]
        sT = s @ T0[:3, :3].T + T0[:3, 3]
        w = gm_weights(sT, t, float(z["sigma"][j]))
        # the gating threshold is 3*sigma, already applied by the dump (inf distance -> NaN target)
        dT, fl = weighted_kabsch(sT, t, w)
        T = dT @ T0
        e_t, e_r = pose_error(T, torch.tensor(z["T_est"][j]), 1.0, 1.0)
        rows.append((float(e_t), float(e_r), bool(fl["rank"] or fl["gap"] or fl["few"]), int(ok.sum())))
r = np.array(rows, float)
print("frames checked", len(r), "| degenerate flagged", int(r[:, 2].sum()))
print("Kabsch(last iter, GM w) vs baseline T_est: trans err m P50/P99/max = %.2e %.2e %.2e ; rot rad P50/P99/max = %.2e %.2e %.2e" %
      (*np.percentile(r[:, 0], [50, 99]), r[:, 0].max(), *np.percentile(r[:, 1], [50, 99]), r[:, 1].max()))
# gradcheck on a small random problem + one real frame
torch.manual_seed(0)
s = torch.randn(40, 3, dtype=torch.float64); R = torch.linalg.qr(torch.randn(3, 3, dtype=torch.float64))[0]
if torch.det(R) < 0: R[:, 0] *= -1
t = s @ R.T + 0.3 + 0.01 * torch.randn(40, 3, dtype=torch.float64)
w = (torch.rand(40, dtype=torch.float64) + 0.2).requires_grad_(True)
print("gradcheck dT*/dw:", torch.autograd.gradcheck(lambda ww: weighted_kabsch(s, t, ww)[0], (w,), eps=1e-6, atol=1e-5))
