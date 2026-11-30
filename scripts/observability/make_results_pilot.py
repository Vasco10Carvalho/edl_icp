"""Builds experiments/observability_study/results_pilot.md from prev_eval.json (S,G,K/C/P x A/B, dA,dB nolc) and pilot_eval.json (+obs)."""
import json, numpy as np
from pathlib import Path
B = Path(__file__).resolve().parents[2] / "experiments/observability_study"
p = json.load(open(B/'prev_eval.json')); o = json.load(open(B/'pilot_eval.json'))
seqs = ['04','06','07','09']; V = ['KA','KB','CA','CB','PA','PB']
cols = {'S':p['S'],'G':p['G']}; cols.update({c:p[c] for c in V}); cols['↓A']=p['dA']; cols['↓B']=p['dB']
cols.update({c+'+obs':o['obs_'+c] for c in V}); names = list(cols)
L = ["# Piloto observabilidade (sem loop closure, 1 corrida por configuração)\n",
 "Tradução % | rotação °/100 m (devkit). τ_n=0.7, τ_w=0.5, w_floor=0.8. S/G: corridas nolc r1.\n",
 "| seq | "+" | ".join(names)+" |", "|"+"---|"*(len(names)+1)]
M = {n:[] for n in names}
for s in seqs:
    row = []
    for n in names:
        t,r = cols[n][s]['devkit'][:2]; M[n].append((t,r)); row.append(f"{t:.3f} \\| {r:.3f}")
    L.append(f"| {s} | "+" | ".join(row)+" |")
mean = {n:np.mean(M[n],axis=0) for n in names}
L.append("| **média 4 seq** | "+" | ".join(f"**{mean[n][0]:.3f} \\| {mean[n][1]:.3f}**" for n in names)+" |")
L += ["\n## Contra S\n","| variante | Δ tradução média (pp) | Δ rotação média | seq com tradução pior que S | seq com rotação pior que S | critério (sem margem de variação) |","|---|---|---|---|---|---|"]
for n in names:
    if n=='S': continue
    dt=[M[n][i][0]-M['S'][i][0] for i in range(4)]; dr=[M[n][i][1]-M['S'][i][1] for i in range(4)]
    wt=sum(x>0 for x in dt); wr=sum(x>0 for x in dr)
    ok = np.mean(dt)<0 and np.mean(dr)<0 and wt<=1 and wr<=1
    L.append(f"| {n} | {np.mean(dt):+.3f} | {np.mean(dr):+.3f} | {wt}/4 | {wr}/4 | {'passa (a confirmar vs variação)' if ok else 'não passa'} |")
(B/'results_pilot.md').write_text("\n".join(L)+"\n"); print("\n".join(L[-17:]))
