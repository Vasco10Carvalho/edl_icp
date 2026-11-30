"""Figures + descriptive stats for docs/reports/resumo_edl.md, from SAVED results only (no new experiments).
Reads docs/reports/fase3_results.json, fase3_diag_net.json, experiments/*_test_*/metrics.json and the `cls` array of the Phase 1/3 extraction parts."""
import json, sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[1]; OUT = ROOT / "docs/reports/resumo_figs"; OUT.mkdir(exist_ok=True)
INK, MUTED, GRID, BG = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
COL = {"base": "#8a8985", "L": "#7b4fd0", "A": "#eb6834", "B": "#2a78d6", "Brn": "#1baf7a"}
NAME = {"base": "baseline", "L": "L (λ V2)", "A": "A softmax", "B": "B EDL", "Brn": "B-rn"}
plt.rcParams.update({"figure.facecolor": BG, "axes.facecolor": BG, "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                     "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": .6, "axes.spines.top": False, "axes.spines.right": False,
                     "font.size": 9, "savefig.dpi": 150})
R = json.load(open(ROOT / "docs/reports/fase3_results.json")); P = R["per_seq"]; D = R["diag_net"]; S = [f"{i:02d}" for i in range(11)]
V = ["L", "A", "B", "Brn"]

# --- Fig 1: relative change per sequence (CV)
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8), sharex=True)
w = 0.2
for j, key in enumerate(["trans", "rot"]):
    for i, v in enumerate(V):
        y = [100 * (P[v][s][key] / P["base"][s][key] - 1) for s in S]
        ax[j].bar(np.arange(11) + (i - 1.5) * w, y, w, color=COL[v], label=NAME[v])
    ax[j].axhline(0, color=INK, lw=.8); ax[j].set_xticks(range(11)); ax[j].set_xticklabels(S)
    ax[j].set_xlabel("sequência"); ax[j].set_ylabel("variação face ao baseline [%] (negativo = melhor)")
    ax[j].set_title("Translação (%)" if key == "trans" else "Rotação (°/100 m)", fontsize=9)
ax[1].legend(frameon=False, ncol=2, fontsize=8); fig.tight_layout(); fig.savefig(OUT / "cv_variacao_por_sequencia.png"); plt.close(fig)

# --- Fig 2: pilot, test block (Phase 2)
names = [("baseline", "none"), ("T", "table"), ("L V2", "lambda_v2"), ("A", "A"), ("B", "B"), ("C (K=10)", "C")]
M = {n: json.load(open(next((ROOT / "experiments").glob(f"*_test_{k}/metrics.json")))) for n, k in names}
fig, ax = plt.subplots(1, 2, figsize=(9, 3.4)); cols = ["#8a8985", "#52514e", COL["L"], COL["A"], COL["B"], "#1baf7a"]
for j, key in enumerate(["trans_pct", "rot_deg_per_100m"]):
    vals = [M[n][key] for n, _ in names]; ax[j].bar(range(6), vals, color=cols)
    ax[j].axhline(vals[0], color=INK, lw=.8, ls=":"); ax[j].set_xticks(range(6)); ax[j].set_xticklabels([n for n, _ in names], rotation=25)
    for i, v in enumerate(vals): ax[j].text(i, v, f"{v:.3f}", ha="center", va="bottom", fontsize=7)
    ax[j].set_title("Translação (%)" if j == 0 else "Rotação (°/100 m)", fontsize=9)
fig.suptitle("Piloto, seq 00, bloco de teste [3875, 4541)", fontsize=9); fig.tight_layout(); fig.savefig(OUT / "piloto_teste.png"); plt.close(fig)

# --- Fig 3: lever arm ratio vs rotation change (per sequence, per variant)
fig, ax = plt.subplots(figsize=(5.6, 4))
mk = {"L": "s", "A": "o", "B": "^", "Brn": "D"}
for v in V:
    x = [D[s][v]["lever_ratio"] for s in S]; y = [100 * (P[v][s]["rot"] / P["base"][s]["rot"] - 1) for s in S]
    ax.scatter(x, y, color=COL[v], marker=mk[v], s=26, label=NAME[v], edgecolor=BG, linewidth=.6)
    ax.annotate("04", (x[4], y[4]), fontsize=7, color=MUTED, xytext=(3, 3), textcoords="offset points")
ax.axhline(0, color=INK, lw=.8); ax.axvline(1, color=INK, lw=.8, ls=":")
ax.set_xlabel("braço efetivo de yaw (razão face ao baseline)"); ax.set_ylabel("variação da rotação face ao baseline [%]"); ax.legend(frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig(OUT / "yaw_braco_vs_rotacao.png"); plt.close(fig)

# --- Fig 4: epistemic signals on unseen sequences
fig, ax = plt.subplots(1, 3, figsize=(11, 3.4)); fc = {"F1": "#2a78d6", "F2": "#eb6834", "F3": "#1baf7a", "F4": "#7b4fd0"}
for j, (key, title) in enumerate([("spearman_vacuity_B", "Spearman(vacuity, erro)"), ("vacuity_mean", "vacuity média"), ("spearman_lowdensity_B", "Spearman(1 − c_dens, erro)")]):
    ax[j].bar(range(11), [D[s]["net"][key] for s in S], color=[fc[D[s]["net"]["fold"]] for s in S]); ax[j].axhline(0, color=INK, lw=.8)
    ax[j].set_xticks(range(11)); ax[j].set_xticklabels(S); ax[j].set_xlabel("sequência (cor = fold do modelo)"); ax[j].set_title(title, fontsize=9)
ax[0].set_ylim(-0.4, 0.4); ax[2].set_ylim(-0.4, 0.4)
from matplotlib.patches import Patch
ax[1].legend(handles=[Patch(color=c, label=f) for f, c in fc.items()], frameon=False, fontsize=8); fig.tight_layout(); fig.savefig(OUT / "epistemico_sequencias.png"); plt.close(fig)

# --- descriptive stats: share of source points in vehicle classes per sequence vs change of L/A/B
veh = {}; ground = {}
for s in S:
    root = ROOT / "data" / f"phase1_kiss_seq{s}"; n = tot = g = 0
    for f in sorted(root.glob("part_*.npz")):
        c = np.load(f)["cls"]; n += np.isin(c, [1, 4, 5]).sum(); g += np.isin(c, [9, 10, 11, 12, 17]).sum(); tot += len(c)
    veh[s] = n / tot; ground[s] = g / tot
print("vehicle share of ICP source points (car, truck, other-vehicle, RangeNet):", {s: round(100 * v, 1) for s, v in veh.items()})
print("ground share:", {s: round(100 * v, 1) for s, v in ground.items()})
from scipy.stats import spearmanr
for v in V:
    t = [100 * (P[v][s]["trans"] / P["base"][s]["trans"] - 1) for s in S]; r = [100 * (P[v][s]["rot"] / P["base"][s]["rot"] - 1) for s in S]
    print(v, "Spearman(vehicle share, dTrans) %.2f ; (vehicle share, dRot) %.2f" % (spearmanr([veh[s] for s in S], t).correlation, spearmanr([veh[s] for s in S], r).correlation))
fig, ax = plt.subplots(figsize=(5.6, 4))
for v in V: ax.scatter([100 * veh[s] for s in S], [100 * (P[v][s]["trans"] / P["base"][s]["trans"] - 1) for s in S], color=COL[v], marker=mk[v], s=26, label=NAME[v], edgecolor=BG, linewidth=.6)
for s in ["01", "03", "04"]: ax.annotate(s, (100 * veh[s], 100 * (P["A"][s]["trans"] / P["base"][s]["trans"] - 1)), fontsize=7, color=MUTED, xytext=(3, 3), textcoords="offset points")
ax.axhline(0, color=INK, lw=.8); ax.set_xlabel("pontos ICP em veículos (RangeNet) [%]"); ax.set_ylabel("variação da translação face ao baseline [%]"); ax.legend(frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig(OUT / "veiculos_vs_translacao.png"); plt.close(fig)
json.dump(dict(vehicle_share=veh, ground_share=ground), open(ROOT / "docs/reports/resumo_stats.json", "w"), indent=1, default=float)
