"""Model C: fine-tune a trained EDL model with the windowed pose loss (weighted Kabsch chain, fixed correspondences).

python scripts/finetune_pose.py --init experiments/<B>/model.pt --K 10 --name C_k10
Selection on VAL windows pose loss. Keeps an EDL-loss regulariser on a stratified point batch (--gamma)."""
import argparse, datetime, json, sys, time
from pathlib import Path
import numpy as np, torch, yaml
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
from edl_icp.dataset import load_split
from edl_icp.sampling import stratified_mask
from edl_icp.model_io import PointNet, raw_to_input, Density, multiplier, save_checkpoint
from edl_icp.losses import edl_loss
from edl_icp.posewin import FrameStore, gt_lidar, window_losses

ap = argparse.ArgumentParser()
ap.add_argument("--init", required=True); ap.add_argument("--K", type=int, default=10); ap.add_argument("--name", required=True)
ap.add_argument("--steps", type=int, default=800); ap.add_argument("--bs", type=int, default=8); ap.add_argument("--lr", type=float, default=1e-4)
ap.add_argument("--gamma", type=float, default=0.5); ap.add_argument("--kl", type=float, default=0.05)
ap.add_argument("--eval_every", type=int, default=100); ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
torch.manual_seed(a.seed); np.random.seed(a.seed); torch.set_num_threads(8)

c = torch.load(a.init, weights_only=False); stats = c["stats"]
net = PointNet(c["kind"]); net.load_state_dict(c["state"]); ck = torch.tensor(c["ck"]); R_ref, clip, mode = c["R_ref"], tuple(c["clip"]), c["mode"]
dens0 = Density(**c["density"]); dens_fixed = lambda h: dens0(h.detach())          # density: frozen stats, no gradient
pl = yaml.safe_load(open(ROOT / "configs/pose_loss.yaml"))
sig_t, sig_r = (pl["sigma_t_K10_m"], pl["sigma_r_K10_rad"]) if a.K == 10 else (pl["sigma_t_K1_m"], pl["sigma_r_K1_rad"])
delta = pl["huber_delta"]
bins = yaml.safe_load(open(ROOT / "configs/bins_seq00.yaml")); edges = np.array(bins["edges_m"])
sp, root = ROOT / "configs/splits_seq00.yaml", ROOT / "data/phase1_kiss_seq00"
G = gt_lidar("00")
keys = ["frame", "xyz", "feat", "cls", "tgt", "d_plane", "valid"]
tr, va = load_split(root, sp, "train", keys), load_split(root, sp, "val", keys)
S_tr, S_va = FrameStore(tr, stats), FrameStore(va, stats)
starts_tr = S_tr.window_starts(a.K, 1); starts_va = S_va.window_starts(a.K, max(1, a.K // 2))
ok = tr["valid"] & np.isfinite(tr["d_plane"]); keep = ok & stratified_mask(tr["cls"], tr["feat"][:, 0], 60000, seed=0)
Xr = torch.from_numpy(raw_to_input(tr["feat"][keep], tr["cls"][keep], stats)); yr = torch.from_numpy(np.digitize(tr["d_plane"][keep], edges)).long()
print(f"K={a.K} sigma_t {sig_t*100:.2f} cm sigma_r {np.degrees(sig_r):.3f} deg | train windows {len(starts_tr)} val windows {len(starts_va)}", flush=True)

def evaluate(use_model=True):
    net.eval()
    with torch.no_grad():
        l, e, sk = window_losses(S_va, G, starts_va, a.K, net, ck, R_ref, clip, dens_fixed, mode, sig_t, sig_r, delta, ste=False, use_model=use_model)
    return float(l), e[:, 0].median().item() * 100, np.degrees(e[:, 1].median().item()), sk

base = evaluate(use_model=False); init = evaluate(True)
print(f"val pose loss: baseline(m=1) {base[0]:.4f} (med |dt| {base[1]:.2f} cm, |dth| {base[2]:.3f} deg) | init {init[0]:.4f} ({init[1]:.2f} cm, {init[2]:.3f} deg)", flush=True)
opt = torch.optim.Adam(net.parameters(), lr=a.lr); rs = np.random.RandomState(a.seed)
best = (init[0], {k: t.clone() for k, t in net.state_dict().items()}, 0); log = [dict(step=0, val_loss=init[0], base=base[0])]
t0 = time.time()
for step in range(1, a.steps + 1):
    net.train(); opt.zero_grad()
    starts = list(rs.choice(starts_tr, a.bs, replace=False))
    lp, _, _ = window_losses(S_tr, G, starts, a.K, net, ck, R_ref, clip, dens_fixed, mode, sig_t, sig_r, delta, ste=True)
    if lp is None: continue
    ib = torch.from_numpy(rs.choice(len(Xr), 8192, replace=False)); alpha = torch.nn.functional.softplus(net(Xr[ib])) + 1.0
    le = edl_loss(alpha, yr[ib], a.kl); (lp + a.gamma * le).backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
    if step % a.eval_every == 0:
        v = evaluate(); log.append(dict(step=step, train_pose=float(lp), train_edl=float(le), val_loss=v[0], med_dt_cm=v[1], med_dth_deg=v[2], sec=time.time() - t0))
        print(log[-1], flush=True)
        if v[0] < best[0]: best = (v[0], {k: t.clone() for k, t in net.state_dict().items()}, step)
net.load_state_dict(best[1]); net.eval()
with torch.no_grad():
    Xt = torch.from_numpy(raw_to_input(tr["feat"][keep], tr["cls"][keep], stats))
    h = torch.cat([net(Xt[i:i + 65536], with_latent=True)[1] for i in range(0, len(Xt), 65536)])
density = Density.fit(h)
out = ROOT / "experiments" / f"{datetime.date.today():%Y-%m-%d}_{a.name}"; out.mkdir(parents=True, exist_ok=True)
save_checkpoint(out / "model.pt", net, stats, c["ck"], R_ref, density, extra=dict(best_step=best[2], args=vars(a), init=a.init))
(out / "train_log.json").write_text(json.dumps(dict(log=log, best_step=best[2], baseline_val_loss=base[0], init_val_loss=init[0], best_val_loss=best[0]), indent=1))
(out / "config.yaml").write_text(yaml.safe_dump(dict(vars(a), sigma_t=sig_t, sigma_r=sig_r, huber_delta=delta)))
print("saved", out, "best step", best[2], "val loss %.4f (baseline %.4f)" % (best[0], base[0]))
