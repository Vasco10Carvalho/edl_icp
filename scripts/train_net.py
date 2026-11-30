"""Train control A (softmax+CE) or model B (EDL) on the stratified TRAIN sample of seq 00; select on VAL loss.

python scripts/train_net.py --kind edl --name B_edl
Fixed seeds; writes experiments/<date>_<name>/{model.pt, train_log.json, config.yaml}.
"""
import argparse, datetime, json, sys, time
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F, yaml
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
from edl_icp.dataset import load_split
from edl_icp.sampling import stratified_mask
from edl_icp.model_io import PointNet, raw_to_input, Density, save_checkpoint
from edl_icp.losses import edl_loss

ap = argparse.ArgumentParser()
ap.add_argument("--kind", choices=["softmax", "edl"], required=True); ap.add_argument("--name", required=True)
ap.add_argument("--epochs", type=int, default=20); ap.add_argument("--bs", type=int, default=8192)
ap.add_argument("--lr", type=float, default=2e-3); ap.add_argument("--kl", type=float, default=0.05)
ap.add_argument("--kl_anneal", type=int, default=10); ap.add_argument("--cap", type=int, default=60000)
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
torch.manual_seed(a.seed); np.random.seed(a.seed); torch.set_num_threads(8)

bins = yaml.safe_load(open(ROOT / "configs/bins_seq00.yaml")); edges = np.array(bins["edges_m"])
ck = torch.tensor(bins["c_k_m"], dtype=torch.float32); R_ref = bins["R_ref_m2"]
sp = ROOT / "configs/splits_seq00.yaml"; root = ROOT / "data/phase1_kiss_seq00"
tr, va = load_split(root, sp, "train", ["feat", "cls", "d_plane", "valid"]), load_split(root, sp, "val", ["feat", "cls", "d_plane", "valid"])
ok = tr["valid"] & np.isfinite(tr["d_plane"]); keep = ok & stratified_mask(tr["cls"], tr["feat"][:, 0], a.cap, seed=a.seed)
okv = va["valid"] & np.isfinite(va["d_plane"])
# standardisation of the 6 geometric inputs from the stratified train sample
f0 = raw_to_input(tr["feat"][keep], tr["cls"][keep])[:, :6]
stats = dict(mean=f0.mean(0), std=f0.std(0) + 1e-6)
Xtr = torch.from_numpy(raw_to_input(tr["feat"][keep], tr["cls"][keep], stats)); ytr = torch.from_numpy(np.digitize(tr["d_plane"][keep], edges)).long()
Xva = torch.from_numpy(raw_to_input(va["feat"][okv], va["cls"][okv], stats)); yva = torch.from_numpy(np.digitize(va["d_plane"][okv], edges)).long()
print(f"train sample {len(Xtr)} val {len(Xva)}", flush=True)

net = PointNet(a.kind); opt = torch.optim.Adam(net.parameters(), lr=a.lr, weight_decay=1e-5)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)

def loss_fn(z, y, ep):
    if a.kind == "softmax":
        return F.cross_entropy(z, y)
    alpha = F.softplus(z) + 1.0
    return edl_loss(alpha, y, a.kl * min(1.0, ep / a.kl_anneal))

def val_nll(ds_X, ds_y):                       # model-agnostic selection metric: NLL of the mean prediction
    net.eval(); tot = 0.0
    with torch.no_grad():
        for i in range(0, len(ds_X), 65536):
            p, _ = net.probs_alpha(net(ds_X[i:i + 65536])); tot += -torch.log(p.gather(1, ds_y[i:i + 65536, None]) + 1e-9).sum().item()
    return tot / len(ds_X)

log, best = [], (1e9, None)
for ep in range(a.epochs):
    net.train(); perm = torch.randperm(len(Xtr)); t0 = time.time(); tl = 0.0
    for i in range(0, len(Xtr), a.bs):
        idx = perm[i:i + a.bs]; opt.zero_grad()
        l = loss_fn(net(Xtr[idx]), ytr[idx], ep); l.backward(); opt.step(); tl += l.item() * len(idx)
    sched.step(); v = val_nll(Xva, yva)
    log.append(dict(epoch=ep, train_loss=tl / len(Xtr), val_nll=v, sec=time.time() - t0)); print(log[-1], flush=True)
    if v < best[0]:
        best = (v, {k: t.clone() for k, t in net.state_dict().items()}, ep)
net.load_state_dict(best[1]); net.eval()
density = None
if a.kind == "edl":
    with torch.no_grad():
        h = torch.cat([net(Xtr[i:i + 65536], with_latent=True)[1] for i in range(0, len(Xtr), 65536)])
    density = Density.fit(h)
out = ROOT / "experiments" / f"{datetime.date.today():%Y-%m-%d}_{a.name}"; out.mkdir(parents=True, exist_ok=True)
save_checkpoint(out / "model.pt", net, stats, bins["c_k_m"], R_ref, density, extra=dict(best_epoch=best[2], args=vars(a)))
(out / "train_log.json").write_text(json.dumps(dict(log=log, best_epoch=best[2], best_val_nll=best[0]), indent=1))
(out / "config.yaml").write_text(yaml.safe_dump(vars(a)))
print("saved", out, "best epoch", best[2], "val nll %.4f" % best[0])
