"""Builds experiments/s_combined/results_full.md (+ results_full.csv) from the 6 combined runs and the reference runs.
devkit evaluator (translation % | rotation deg/100m). Means over sequences 01-10: simple (mean of per-sequence values) and
weighted by number of devkit segments (what the devkit pools; ~ proportional to trajectory length)."""
import sys, json, csv
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "scripts"))
import eval_kitti as K
import sys as _sys; _sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src")); from edl_icp.paths import KITTI_ROOT, WORK_DIR
GT = (KITTI_ROOT / "poses")
SEQS = [f"{i:02d}" for i in range(1, 11)]
RUNS = (WORK_DIR / "s_comb_runs"); E = ROOT / "experiments"
def ev(path, s):
    p = Path(path) / "poses" / f"{s}.txt"
    if not p.exists() or p.stat().st_size == 0: return None
    t, r, k = K.kitti_rpe(K.load(GT / f"{s}.txt"), K.load(p)); return (t, r, k)
ref = {"S (run1)": E / "2026-11-25_p4_baselines/S_run1", "S (run2)": E / "2026-11-25_p4_baselines/S_run2"}
orig = {"S+KA orig": E / "2026-11-26_p4_pilot/S+A", "S+KB orig": E / "2026-11-26_p4_pilot/S+B",
        "S+CA orig": E / "2026-11-26_p4_point1/S+Acal", "S+CB orig": E / "2026-11-26_p4_point1/S+Bcal",
        "S+PA orig": E / "2026-11-26_p4_point2/S+Ap4s", "S+PB orig": E / "2026-11-26_p4_point2/S+Bp4s"}
comb = {f"S+{c} comb": RUNS / f"SC_{c}" for c in ["KA", "KB", "CA", "CB", "PA", "PB"]}
rows = {**ref, **comb, **orig}
R = {n: {s: ev(d, s) for s in SEQS} for n, d in rows.items()}
def means(n):
    v = [R[n][s] for s in SEQS if R[n][s]]
    if len(v) < len(SEQS): return None
    a = np.array(v); w = a[:, 2]
    return a[:, 0].mean(), a[:, 1].mean(), (a[:, 0] * w).sum() / w.sum(), (a[:, 1] * w).sum() / w.sum()
M = {n: means(n) for n in rows}
cell = lambda x: "–" if x is None else f"{x[0]:.3f} \\| {x[1]:.3f}"
L = ["# S+sem combinado (w = 0.5·w_S + 0.5·w_sem), COM loop closure — devkit, tradução % | rotação °/100 m\n",
     "Uma corrida por configuração. S: corridas de referência (run1 usada como referência; run2 só difere na 02). `comb` = esta experiência; `orig` = variante original (m sem mistura), só existe para 04, 06, 07, 09 (piloto com loop closure; "
     "K = secção 9, C = secção 10, P = secção 11).\n",
     "| seq | " + " | ".join(rows) + " |", "|" + "---|" * (len(rows) + 1)]
for s in SEQS: L.append(f"| {s} | " + " | ".join(cell(R[n][s]) for n in rows) + " |")
L.append("| **média simples 01–10** | " + " | ".join("–" if M[n] is None else f"**{M[n][0]:.3f} \\| {M[n][1]:.3f}**" for n in rows) + " |")
L.append("| **média ponderada (nº de segmentos devkit)** | " + " | ".join("–" if M[n] is None else f"**{M[n][2]:.3f} \\| {M[n][3]:.3f}**" for n in rows) + " |")
# same-4-seq comparison with originals
four = ["04", "06", "07", "09"]
L += ["\n## Média das 4 sequências com variante original (04, 06, 07, 09)\n", "| config | comb | orig | S |", "|---|---|---|---|"]
def m4(n):
    v = [R[n][s] for s in four if R[n][s]]; return None if len(v) < 4 else (np.mean([x[0] for x in v]), np.mean([x[1] for x in v]))
for c in ["KA", "KB", "CA", "CB", "PA", "PB"]:
    a, b, s = m4(f"S+{c} comb"), m4(f"S+{c} orig"), m4("S (run1)")
    L.append(f"| S+{c} | {cell(a)} | {cell(b)} | {cell(s)} |")
open(ROOT / "experiments/s_combined/results_full.md", "w").write("\n".join(L) + "\n")
with open(ROOT / "experiments/s_combined/results_full.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["config", "seq", "trans_pct", "rot_deg100m", "segments"])
    for n in rows:
        for s in SEQS:
            if R[n][s]: w.writerow([n, s, f"{R[n][s][0]:.4f}", f"{R[n][s][1]:.4f}", R[n][s][2]])
print("\n".join(L))
