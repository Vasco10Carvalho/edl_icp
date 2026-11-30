"""Delta vs baseline (same cold start) of translation [%] and rotation [deg/100m], per method, over shifted cold starts."""
import glob, json, re
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[1]
BLUE, ORANGE, INK, MUTED, GRID, BG = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
plt.rcParams.update({"figure.facecolor": BG, "axes.facecolor": BG, "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                     "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": .6, "axes.spines.top": False, "axes.spines.right": False, "font.size": 9, "savefig.dpi": 140})
R = {}
for f in glob.glob(str(ROOT / "experiments/*/metrics.json")):
    m = json.load(open(f)); mt = re.match(r"^(val|test)(?:off(-?\d+))?_(.+)$", m["name"])
    if mt: R.setdefault((mt.group(1), mt.group(3)), {})[mt.group(2) or "0"] = (m["trans_pct"], m["rot_deg_per_100m"])
meth = [("table", "T"), ("lambda_v2", "L (V2)"), ("A", "A"), ("B", "B"), ("C", "C")]
fig, ax = plt.subplots(2, 2, figsize=(9, 5.4), sharex=True)
for ci, blk in enumerate(["val", "test"]):
    base = R[(blk, "none")]
    for ri, (idx, lab) in enumerate([(0, "Δ translation [% abs]"), (1, "Δ rotation [deg/100m]")]):
        a = ax[ri, ci]; a.axhline(0, color=INK, lw=.8)
        for xi, (key, name) in enumerate(meth):
            d = R.get((blk, key), {}); dv = [d[o][idx] - base[o][idx] for o in d if o in base]
            a.scatter(xi + np.linspace(-.18, .18, len(dv)), dv, s=14, color=BLUE, alpha=.8, zorder=3)
            a.hlines(np.mean(dv), xi - .3, xi + .3, color=ORANGE, lw=2.2, zorder=4)
        a.set_xticks(range(len(meth))); a.set_xticklabels([n for _, n in meth]); a.set_ylabel(lab if ci == 0 else "")
        if ri == 0: a.set_title(f"{blk} block (below 0 = better than baseline)", fontsize=9)
fig.tight_layout(); (ROOT / "docs/reports/fase2_figs").mkdir(parents=True, exist_ok=True); fig.savefig(ROOT / "docs/reports/fase2_figs/odometria_deltas.png")
