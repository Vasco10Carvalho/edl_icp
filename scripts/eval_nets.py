"""Network-level metrics (per-bin accuracy, calibration/ECE, risk-error correlation, vacuity/density behaviour) for
T (table), A (softmax), B (EDL), C... on VAL and TEST blocks. Usage: eval_nets.py name=path/to/model.pt ... (T is always added)."""
import json, sys
from pathlib import Path
import numpy as np, torch, yaml
from scipy.stats import spearmanr
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
from edl_icp.dataset import load_split
from edl_icp.model_io import PointNet, raw_to_input, Density, multiplier
from edl_icp.weighting import fit_table, table_key

bins = yaml.safe_load(open(ROOT / "configs/bins_seq00.yaml")); edges = np.array(bins["edges_m"]); ck = np.array(bins["c_k_m"]); R_ref = bins["R_ref_m2"]
sp, root = ROOT / "configs/splits_seq00.yaml", ROOT / "data/phase1_kiss_seq00"
BLUE, ORANGE, GREEN, INK, MUTED, GRID, BG = "#2a78d6", "#eb6834", "#1baf7a", "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
plt.rcParams.update({"figure.facecolor": BG, "axes.facecolor": BG, "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "xtick.color": MUTED,
                     "ytick.color": MUTED, "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": .6,
                     "axes.spines.top": False, "axes.spines.right": False, "font.size": 9, "savefig.dpi": 140})
FIG = ROOT / "docs/reports/fase2_figs"; FIG.mkdir(parents=True, exist_ok=True)
COL = {"T": MUTED, "A": ORANGE, "B": BLUE, "C": GREEN}


def auroc(score, pos):
    from scipy.stats import rankdata
    r = rankdata(score); n1 = pos.sum(); n0 = len(pos) - n1
    return float((r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def predict(name, spec, d, ok):
    if spec == "T":
        tr = load_split(root, sp, "train", ["feat", "cls", "d_plane", "valid"]); o = tr["valid"] & np.isfinite(tr["d_plane"])
        P = fit_table(tr["feat"][o], tr["cls"][o], np.digitize(tr["d_plane"][o], edges))
        kf, _ = table_key(d["feat"][ok], d["cls"][ok]); return P[kf], None, None
    c = torch.load(spec, weights_only=False); net = PointNet(c["kind"]); net.load_state_dict(c["state"]); net.eval()
    X = torch.from_numpy(raw_to_input(d["feat"][ok], d["cls"][ok], c["stats"]))
    dens = Density(**c["density"]) if c["density"] is not None else None
    ps, Ss, cd = [], [], []
    with torch.no_grad():
        for i in range(0, len(X), 65536):
            z, h = net(X[i:i + 65536], with_latent=True); p, al = net.probs_alpha(z); ps.append(p.numpy())
            if al is not None: Ss.append(al.sum(-1).numpy())
            if dens is not None: cd.append(dens(h).numpy())
    return np.concatenate(ps), (np.concatenate(Ss) if Ss else None), (np.concatenate(cd) if cd else None)


def metrics(P, S, cd, e, y):
    n = len(y); pred = P.argmax(1); conf = P.max(1); correct = pred == y
    R = P @ ck ** 2; out = dict(n=int(n), nll=float(-np.log(P[np.arange(n), y] + 1e-9).mean()), acc=float(correct.mean()),
                                recall_per_bin=[float((pred[y == k] == k).mean()) for k in range(5)],
                                spearman_R_e=float(spearmanr(R, e).correlation), mean_R=float(R.mean()), median_R=float(np.median(R)))
    edgs = np.linspace(0, 1, 16)[1:-1]; b = np.digitize(conf, np.linspace(1 / 5, 1, 16)[1:-1])
    ece = 0.0; rel = []
    for k in range(15):
        mk = b == k
        if mk.sum() > 0:
            ece += mk.mean() * abs(correct[mk].mean() - conf[mk].mean()); rel.append((float(conf[mk].mean()), float(correct[mk].mean()), int(mk.sum())))
    out["ece"] = float(ece); out["reliability"] = rel
    q = np.quantile(R, np.linspace(0, 1, 11)); qi = np.clip(np.digitize(R, q[1:-1]), 0, 9)       # risk calibration by decile
    out["risk_calib"] = [(float(R[qi == i].mean()), float((ck[y[qi == i]] ** 2).mean())) for i in range(10)]
    if S is not None:
        u = 5.0 / S
        out["vacuity"] = dict(mean=float(u.mean()), p5_p95=[float(np.percentile(u, 5)), float(np.percentile(u, 95))],
                              by_true_bin=[float(u[y == k].mean()) for k in range(5)], correct=float(u[correct].mean()), wrong=float(u[~correct].mean()),
                              auroc_misclass_vacuity=auroc(u, ~correct), auroc_misclass_1minusmaxp=auroc(1 - conf, ~correct),
                              S_p5_p50_p95=[float(np.percentile(S, q)) for q in (5, 50, 95)])
    if cd is not None:
        out["c_density"] = dict(mean=float(cd.mean()), p5_p50=[float(np.percentile(cd, 5)), float(np.median(cd))], frac_below_0p5=float((cd < .5).mean()))
    return out


def main():
    models = {"T": "T"}
    for a in sys.argv[1:]:
        k, v = a.split("=", 1); models[k] = v
    res = {}; curves = {}
    for split in ["val", "test"]:
        d = load_split(root, sp, split, ["feat", "cls", "d_plane", "valid"]); ok = d["valid"] & np.isfinite(d["d_plane"])
        e = d["d_plane"][ok].astype(np.float64); y = np.digitize(e, edges)
        res[split] = {}
        for name, spec in models.items():
            P, S, cd = predict(name, spec, d, ok); res[split][name] = metrics(P, S, cd, e, y); curves[(split, name)] = res[split][name]
    (ROOT / "docs/reports/fase2_net_metrics.json").write_text(json.dumps(res, indent=1))
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
    for name in models:
        r = curves[("test", name)]["reliability"]; ax[0].plot([c for c, a, n in r], [a for c, a, n in r], marker="o", ms=3, lw=1.8, color=COL.get(name[0], BLUE), label=name)
        rc = curves[("test", name)]["risk_calib"]; ax[1].plot([a * 1e4 for a, b in rc], [b * 1e4 for a, b in rc], marker="o", ms=3, lw=1.8, color=COL.get(name[0], BLUE), label=name)
    ax[0].plot([0.2, 1], [0.2, 1], color=INK, lw=.8, ls=":"); ax[0].set_xlabel("confidence (max p̄)"); ax[0].set_ylabel("accuracy"); ax[0].set_title("Reliability (test)", fontsize=9); ax[0].legend(frameon=False)
    mx = max(a for name in models for a, b in curves[("test", name)]["risk_calib"]) * 1e4
    ax[1].plot([0, mx], [0, mx], color=INK, lw=.8, ls=":"); ax[1].set_xlabel("predicted R [cm²]"); ax[1].set_ylabel("realised c_y² [cm²]"); ax[1].set_title("Risk calibration by decile (test)", fontsize=9)
    fig.tight_layout(); fig.savefig(FIG / "calibracao.png"); plt.close(fig)
    f = lambda v: round(v, 3)
    for split in res:
        print(f"--- {split}")
        for name, r in res[split].items():
            line = f"{name:3s} n={r['n']} nll {f(r['nll'])} acc {f(r['acc'])} ece {f(r['ece'])} spearman(R,e) {f(r['spearman_R_e'])} recall/bin {[f(x) for x in r['recall_per_bin']]}"
            if "vacuity" in r: line += f"\n     vacuity mean {f(r['vacuity']['mean'])} by true bin {[f(x) for x in r['vacuity']['by_true_bin']]} correct {f(r['vacuity']['correct'])} wrong {f(r['vacuity']['wrong'])} AUROC(u) {f(r['vacuity']['auroc_misclass_vacuity'])} vs AUROC(1-maxp) {f(r['vacuity']['auroc_misclass_1minusmaxp'])} S p5/50/95 {[round(x,1) for x in r['vacuity']['S_p5_p50_p95']]}"
            if "c_density" in r: line += f"\n     c_density mean {f(r['c_density']['mean'])} p5/p50 {[f(x) for x in r['c_density']['p5_p50']]} frac<0.5 {f(r['c_density']['frac_below_0p5'])}"
            print(line)


if __name__ == "__main__":
    main()
