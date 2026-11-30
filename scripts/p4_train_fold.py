"""Phase 4 point 2 (adapted from p3_train_fold.py): same networks/hyper-parameters/folds/seed, trained on SuMa++ projection winners with SuMa++ residual targets.\nPhase 3 docstring: train control A (softmax) and model B (EDL) for one fold, on the TRAIN sequences of that fold only.

python scripts/p3_train_fold.py --fold F1
 - TRAIN sequences = all 11 sequences minus the fold's. Per train sequence: val block = last 15 % of frames, 50-frame margin
   before it, the rest is train. The val block is used ONLY to pick the epoch (NLL of the mean prediction).
 - Hyper-parameters = Phase 2 (configs/phase3.yaml). c_k = RMS of the plane distance inside each bin (edges fixed), recomputed
   on the fold's train points. R_ref = median of the PREDICTED risk R on the fold's train points (per model).
 - Also stores, per model, the mean multiplier in each range bin on the train points (used by B-rn).
Writes experiments/<date>_p3_<fold>_<A|B>/{model.pt, train_log.json, fold.json}.
"""
import argparse, datetime, json, os, sys, time
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F, yaml
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
from edl_icp.dataset import load_range
from edl_icp.sampling import stratified_mask, RANGE_EDGES
from edl_icp.model_io import PointNet, raw_to_input, Density, multiplier, save_checkpoint
from edl_icp.losses import edl_loss

ap = argparse.ArgumentParser(); ap.add_argument("--fold", required=True); ap.add_argument("--threads", type=int, default=8)
ap.add_argument("--seed", type=int, default=0); ap.add_argument("--date", default=f"{datetime.date.today():%Y-%m-%d}")
a = ap.parse_args()
cfg = yaml.safe_load(open(ROOT / "configs/phase3.yaml")); nc = dict(cfg["network"]); nc["seed"] = a.seed   # seed 0 = the original runs
torch.set_num_threads(a.threads)
import sys as _sys; _sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src")); from edl_icp.paths import KITTI_ROOT, WORK_DIR
DATA = (KITTI_ROOT / "sequences")
edges = np.array(cfg["bins_edges_m"]); KEYS = ["feat", "cls", "d_plane", "valid"]
all_seqs = [f"{i:02d}" for i in range(11)]; train_seqs = [s for s in all_seqs if s not in cfg["folds"][a.fold]]
print("fold", a.fold, "test", cfg["folds"][a.fold], "train", train_seqs, flush=True)

P4 = (WORK_DIR / "p4_data"); CAPC = 1.0
def cat(ds): return {k: np.concatenate([d[k] for d in ds]) for k in ds[0]}
tr_parts, va_parts, ranges = [], [], {}
for s in train_seqs:
    z = np.load(P4 / f"{s}.npz"); n = len(os.listdir(DATA / s / "velodyne")); cut = int(round((1 - cfg["val_fraction"]) * n)); fr = z["frame"]
    ranges[s] = dict(n=n, train=[0, cut - cfg["val_margin"]], val=[cut, n])
    mk = lambda m: dict(feat=z["feat"][m], cls=z["cls"][m], d_plane=z["tgt"][m], valid=np.ones(int(m.sum()), bool), res_est=z["res_est"][m], valid_est=z["valid_est"][m])
    tr_parts.append(mk(fr < cut - cfg["val_margin"])); va_parts.append(mk(fr >= cut))
tr, va = cat(tr_parts), cat(va_parts); del tr_parts, va_parts
# bins recomputed on SuMa++ data: noise floor = median |residual| at the ESTIMATED pose over the fold's train inliers; edges = floor x {1,2,4,8}
floor = float(np.median(tr["res_est"][tr["valid_est"]])); edges = floor * np.array([1.0, 2.0, 4.0, 8.0]); print("floor cm", floor * 100, "edges cm", edges * 100, flush=True)
ok = tr["valid"] & np.isfinite(tr["d_plane"]); okv = va["valid"] & np.isfinite(va["d_plane"])
e_all = tr["d_plane"][ok].astype(np.float64); y_all = np.digitize(e_all, edges)
ck_np = np.array([np.sqrt(np.mean(np.minimum(e_all[y_all == k], CAPC) ** 2)) for k in range(5)]); ck = torch.tensor(ck_np, dtype=torch.float32)
print("c_k cm", np.round(ck_np * 100, 3), "train pts", int(ok.sum()), "val pts", int(okv.sum()), flush=True)

for kind, tag in [("softmax", "A"), ("edl", "B")]:
    torch.manual_seed(nc["seed"]); np.random.seed(nc["seed"])
    keep = ok & stratified_mask(tr["cls"], tr["feat"][:, 0], nc["cap_per_cell"], seed=nc["seed"])
    f0 = raw_to_input(tr["feat"][keep], tr["cls"][keep])[:, :6]; stats = dict(mean=f0.mean(0), std=f0.std(0) + 1e-6)
    Xtr = torch.from_numpy(raw_to_input(tr["feat"][keep], tr["cls"][keep], stats)); ytr = torch.from_numpy(np.digitize(tr["d_plane"][keep], edges)).long()
    Xva = torch.from_numpy(raw_to_input(va["feat"][okv], va["cls"][okv], stats)); yva = torch.from_numpy(np.digitize(va["d_plane"][okv], edges)).long()
    print(tag, "train sample", len(Xtr), flush=True)
    net = PointNet(kind); opt = torch.optim.Adam(net.parameters(), lr=nc["lr"], weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, nc["epochs"])

    def loss_fn(z, y, ep):
        if kind == "softmax":
            return F.cross_entropy(z, y)
        return edl_loss(F.softplus(z) + 1.0, y, nc["kl"] * min(1.0, ep / nc["kl_anneal"]))

    def val_nll():
        net.eval(); tot = 0.0
        with torch.no_grad():
            for i in range(0, len(Xva), 65536):
                p, _ = net.probs_alpha(net(Xva[i:i + 65536])); tot += -torch.log(p.gather(1, yva[i:i + 65536, None]) + 1e-9).sum().item()
        return tot / len(Xva)

    log, best = [], (1e9, None, -1)
    for ep in range(nc["epochs"]):
        net.train(); perm = torch.randperm(len(Xtr)); t0 = time.time(); tl = 0.0
        for i in range(0, len(Xtr), nc["bs"]):
            idx = perm[i:i + nc["bs"]]; opt.zero_grad(); l = loss_fn(net(Xtr[idx]), ytr[idx], ep); l.backward(); opt.step(); tl += l.item() * len(idx)
        sched.step(); v = val_nll(); log.append(dict(epoch=ep, train_loss=tl / len(Xtr), val_nll=v, sec=time.time() - t0)); print(tag, log[-1], flush=True)
        if v < best[0]:
            best = (v, {k: t.clone() for k, t in net.state_dict().items()}, ep)
    net.load_state_dict(best[1]); net.eval()
    density = None
    if kind == "edl":
        with torch.no_grad():
            h = torch.cat([net(Xtr[i:i + 65536], with_latent=True)[1] for i in range(0, len(Xtr), 65536)])
        density = Density.fit(h)
    # R_ref = median predicted R over ALL train points; range means of the resulting multiplier (for B-rn)
    Xall = torch.from_numpy(raw_to_input(tr["feat"][ok], tr["cls"][ok], stats)); Rs = []
    with torch.no_grad():
        for i in range(0, len(Xall), 65536):
            Rs.append((net.probs_alpha(net(Xall[i:i + 65536]))[0] @ ck ** 2).numpy())
    R_ref = float(np.median(np.concatenate(Rs)))
    rb = np.clip(np.searchsorted(RANGE_EDGES, tr["feat"][ok][:, 0], side="right") - 1, 0, 4); ms = []
    with torch.no_grad():
        for i in range(0, len(Xall), 65536):
            z, h = net(Xall[i:i + 65536], with_latent=True)
            ms.append(multiplier(net, z, h, ck, R_ref, (0.25, 1.75), density=density, mode="full")[0].numpy())
    m = np.concatenate(ms); range_means = [float(m[rb == b].mean()) for b in range(5)]
    frac_floor = float((m <= 0.2501).mean()); frac_ceil = float((m >= 1.7499).mean())
    pfx = "p4s" if a.seed == 0 else f"p4ss{a.seed}"
    out = ROOT / "experiments" / f"{a.date}_{pfx}_{a.fold}_{tag}"; out.mkdir(parents=True, exist_ok=True)
    save_checkpoint(out / "model.pt", net, stats, ck_np, R_ref, density,
                    extra=dict(best_epoch=best[2], fold=a.fold, train_seqs=train_seqs, range_means=range_means, edges_m=list(map(float, edges)), floor_m=floor, args=dict(kind=kind, **nc)))
    (out / "train_log.json").write_text(json.dumps(dict(log=log, best_epoch=best[2], best_val_nll=best[0]), indent=1))
    (out / "fold.json").write_text(json.dumps(dict(fold=a.fold, test_seqs=cfg["folds"][a.fold], train_seqs=train_seqs, ranges=ranges,
                                                   c_k_m=list(map(float, ck_np)), R_ref_m2=R_ref, range_means=range_means,
                                                   frac_m_at_floor=frac_floor, frac_m_at_ceil=frac_ceil, mean_m=float(m.mean())), indent=1))
    print(f"saved {out} best epoch {best[2]} val nll {best[0]:.4f} R_ref {R_ref:.5f} range_means {np.round(range_means, 3)} floor {frac_floor:.3f} ceil {frac_ceil:.3f}", flush=True)
