"""Two extra tables from the combined runs: (1) sequences 02-10 (without 01); (2) difference vs S (run1), per sequence and mean (seq 01-10 and 02-10)."""
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "scripts"))
import eval_kitti as K
import sys as _sys; _sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src")); from edl_icp.paths import KITTI_ROOT, WORK_DIR
GT = (KITTI_ROOT / "poses")
RUNS = (WORK_DIR / "s_comb_runs"); E = ROOT / "experiments"
SEQ = [f"{i:02d}" for i in range(1, 11)]; CF = ["KA", "KB", "CA", "CB", "PA", "PB"]
def ev(d, s):
    p = Path(d) / "poses" / f"{s}.txt"
    if not p.exists() or p.stat().st_size == 0: return None
    return K.kitti_rpe(K.load(GT / f"{s}.txt"), K.load(p))
R = {"S": {s: ev(E / "2026-11-25_p4_baselines/S_run1", s) for s in SEQ}}
for c in CF: R[f"S+{c}"] = {s: ev(RUNS / f"SC_{c}", s) for s in SEQ}
def mean(n, seqs):
    v = [R[n][s] for s in seqs]
    if any(x is None for x in v): return None
    a = np.array(v); w = a[:, 2]
    return a[:, 0].mean(), a[:, 1].mean(), (a[:, 0] * w).sum() / w.sum(), (a[:, 1] * w).sum() / w.sum()
f = lambda x: "–" if x is None else f"{x[0]:.3f} \\| {x[1]:.3f}"
names = list(R)
S2 = SEQ[1:]
L = ["# Tabela 1 — sequências 02–10 (sem a 01), com loop closure, devkit: tradução % | rotação °/100 m\n", "| seq | " + " | ".join(names) + " |", "|" + "---|" * (len(names) + 1)]
for s in S2: L.append(f"| {s} | " + " | ".join(f(R[n][s]) for n in names) + " |")
M = {n: mean(n, S2) for n in names}
L.append("| **média simples 02–10** | " + " | ".join("–" if M[n] is None else f"**{M[n][0]:.3f} \\| {M[n][1]:.3f}**" for n in names) + " |")
L.append("| **média ponderada (segmentos)** | " + " | ".join("–" if M[n] is None else f"**{M[n][2]:.3f} \\| {M[n][3]:.3f}**" for n in names) + " |")
L += ["\n# Tabela 2 — diferença face ao SuMa++ (S, run1): Δ tradução (pp) | Δ rotação (°/100 m); negativo = melhor que o S\n", "| seq | " + " | ".join(names[1:]) + " |", "|" + "---|" * len(names)]
d = lambda n, s: None if R[n][s] is None else (R[n][s][0] - R["S"][s][0], R[n][s][1] - R["S"][s][1])
fd = lambda x: "–" if x is None else f"{x[0]:+.3f} \\| {x[1]:+.3f}"
for s in SEQ: L.append(f"| {s} | " + " | ".join(fd(d(n, s)) for n in names[1:]) + " |")
for lab, seqs in (("01–10", SEQ), ("02–10", S2)):
    row = []
    for n in names[1:]:
        m, ms = mean(n, seqs), mean("S", seqs)
        row.append("–" if m is None else f"**{m[0]-ms[0]:+.3f} \\| {m[1]-ms[1]:+.3f}**")
    L.append(f"| **Δ média simples {lab}** | " + " | ".join(row) + " |")
    row = []
    for n in names[1:]:
        m, ms = mean(n, seqs), mean("S", seqs)
        row.append("–" if m is None else f"**{m[2]-ms[2]:+.3f} \\| {m[3]-ms[3]:+.3f}**")
    L.append(f"| **Δ média ponderada {lab}** | " + " | ".join(row) + " |")
(ROOT / "experiments/s_combined/tables_no01_vsS.md").write_text("\n".join(L) + "\n"); print("\n".join(L))
