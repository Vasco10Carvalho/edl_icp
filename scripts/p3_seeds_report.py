"""Seeds 0/1/2 for A, B, B-rn (L and baseline are deterministic). Reading criterion fixed before running (user, 2026-11-23):
 - per variant: mean over the 11 sequences per seed, mean +- std over the 3 seeds (ddof=1) and [min, max];
 - 'within variance' reading 1: the baseline mean lies inside [min, max] of the 3 seeds;  reading 2: |mean - baseline| < 2 x std;
 - number of seeds (of 3) whose 11-sequence mean passes the Phase 3 criterion (better mean trans AND rot, rot worse on <= 4 of 11).
Usage: p3_seeds_report.py <date>. Writes docs/reports/fase3_seeds.json and prints markdown."""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; D = sys.argv[1]; S = [f"{i:02d}" for i in range(11)]
def load(pfx, v):
    return {s: json.load(open(ROOT / "experiments" / f"{D}_{pfx}_{v}_{s}" / "metrics.json")) for s in S}
base = load("p3", "base"); bt = np.array([base[s]["trans_pct"] for s in S]); br = np.array([base[s]["rot_deg_per_100m"] for s in S])
out = dict(baseline=dict(trans=float(bt.mean()), rot=float(br.mean()))); rows = []
for v in ["A", "B", "Brn"]:
    per = []
    for seed in (0, 1, 2):
        m = load("p3" if seed == 0 else f"p3s{seed}", v)
        t = np.array([m[s]["trans_pct"] for s in S]); r = np.array([m[s]["rot_deg_per_100m"] for s in S])
        worse = int((r > br).sum()); passes = bool(t.mean() < bt.mean() and r.mean() < br.mean() and worse <= 4)
        per.append(dict(seed=seed, trans=float(t.mean()), rot=float(r.mean()), rot_worse=worse, trans_worse=int((t > bt).sum()), passes=passes,
                        fails=int(sum(m[s]["tracking_failures"] for s in S)), per_seq_trans=t.tolist(), per_seq_rot=r.tolist()))
    d = {}
    for k, ref in [("trans", bt.mean()), ("rot", br.mean())]:
        x = np.array([p[k] for p in per]); sd = float(x.std(ddof=1))
        d[k] = dict(per_seed=x.tolist(), mean=float(x.mean()), std=sd, min=float(x.min()), max=float(x.max()), baseline=float(ref),
                    diff=float(x.mean() - ref), baseline_in_range=bool(x.min() <= ref <= x.max()), diff_lt_2std=bool(abs(x.mean() - ref) < 2 * sd))
    d["seeds_passing"] = int(sum(p["passes"] for p in per)); d["rot_worse"] = [p["rot_worse"] for p in per]; d["trans_worse"] = [p["trans_worse"] for p in per]
    d["per"] = per; out[v] = d
    rows.append(v)
(ROOT / "docs/reports/fase3_seeds.json").write_text(json.dumps(out, indent=1))
f = lambda x: f"{x:.4f}"
print(f"baseline (determinístico): {f(bt.mean())} | {f(br.mean())}")
print("| variante | seed 0 | seed 1 | seed 2 | média ± desvio | [mín, máx] | seeds que passam |"); print("|---|---|---|---|---|---|---|")
for v in rows:
    d = out[v]; ps = d["per"]
    print(f"| {v} | " + " | ".join(f"{f(p['trans'])} \\| {f(p['rot'])}" for p in ps) + f" | {f(d['trans']['mean'])} ± {f(d['trans']['std'])} \\| {f(d['rot']['mean'])} ± {f(d['rot']['std'])} | "
          f"[{f(d['trans']['min'])}, {f(d['trans']['max'])}] \\| [{f(d['rot']['min'])}, {f(d['rot']['max'])}] | {d['seeds_passing']}/3 |")
print("\nDentro da variância (translação | rotação):")
for v in rows:
    d = out[v]; print(f"{v}: leitura 1 (baseline em [mín,máx]) {d['trans']['baseline_in_range']} | {d['rot']['baseline_in_range']}; leitura 2 (|Δ| < 2·desvio) {d['trans']['diff_lt_2std']} | {d['rot']['diff_lt_2std']}; Δ médio {d['trans']['diff']:+.4f} | {d['rot']['diff']:+.4f}; rot pior em {d['rot_worse']}; falhas {[p['fails'] for p in d['per']]}")
