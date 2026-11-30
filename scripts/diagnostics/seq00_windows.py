"""Seq 00: where does S degrade? Per-frame 100 m segment errors of the reference S runs (loop closure ON: S_run1, S_run2) and of S without loop closure,
against GT. Also lists the [PGO] events of the LC runs from stdout. Writes experiments/diag_seq04_seq00/seq00/{window_errors.csv, diag_seq00_critical_windows.txt}.
A 'critical window' = contiguous frames where the segment translation error rate (100 m segments, %) of the LC run exceeds 2x its no-LC counterpart AND 2 %,
plus the frames where the LC pose first departs from the no-LC pose by > 1 m."""
import re, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import eval_kitti as K
import sys as _sys; _sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src")); from edl_icp.paths import KITTI_ROOT, WORK_DIR
R = (WORK_DIR / "suma_runs"); OUT = Path(__file__).resolve().parents[2] / "experiments/diag_seq04_seq00/seq00"
GT = K.load(KITTI_ROOT / "poses/00.txt")
runs = {"S_lc1": R / "S_run1/poses/00.txt", "S_lc2": R / "S_run2/poses/00.txt", "S_nolc": R / "nolc_S_r1/poses/00.txt"}
P = {k: K.load(v) for k, v in runs.items()}; n = min(len(GT), *[len(p) for p in P.values()])
d = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(GT[:n, :3, 3], axis=0), axis=1))]

def seg_err(est, L=100.0):
    t = np.full(n, np.nan); r = np.full(n, np.nan)
    for f in range(n):
        idx = np.nonzero(d[f:] > d[f] + L)[0]
        if len(idx) == 0: break
        l = f + idx[0]; E = np.linalg.inv(np.linalg.inv(est[f]) @ est[l]) @ (np.linalg.inv(GT[f]) @ GT[l])
        t[f] = 100 * np.linalg.norm(E[:3, 3]) / L; r[f] = np.degrees(np.arccos(np.clip(0.5 * (np.trace(E[:3, :3]) - 1), -1, 1))) / L * 100
    return t, r
S = {k: seg_err(p[:n]) for k, p in P.items()}
pos_err = {k: np.linalg.norm(p[:n, :3, 3] - GT[:n, :3, 3], axis=1) for k, p in P.items()}
dev = {k: np.linalg.norm(P[k][:n, :3, 3] - P["S_nolc"][:n, :3, 3], axis=1) for k in ("S_lc1", "S_lc2")}
with open(OUT / "window_errors.csv", "w") as f:
    f.write("frame,gt_dist_m," + ",".join(f"{k}_segT,{k}_segR,{k}_poserr" for k in P) + ",lc1_dev_from_nolc,lc2_dev_from_nolc\n")
    for i in range(n):
        f.write(f"{i},{d[i]:.2f}," + ",".join(f"{S[k][0][i]:.4f},{S[k][1][i]:.4f},{pos_err[k][i]:.3f}" for k in P) + f",{dev['S_lc1'][i]:.3f},{dev['S_lc2'][i]:.3f}\n")

def windows(mask, gap=20):
    w, s, last = [], None, None
    for i in np.nonzero(mask)[0]:
        if s is None: s = last = i
        elif i - last <= gap: last = i
        else: w.append((s, last)); s = last = i
    if s is not None: w.append((s, last))
    return w

lines = ["# Seq 00 — janelas onde o S degrada (frames, distância GT em m)", "",
 "NOTA (ver tracking_summary.txt): as poses guardadas pelo SuMa++ são as do pose graph FINAL. O tracking das corridas LC e noLC é idêntico ao bit até ao frame 1367;",
 "a divergência 'a partir do frame ~10' abaixo é a otimização do grafo (primeiro loop closure aceite em t=1362, otimização lançada em t=1368) a deformar a trajetória",
 "retroativamente. Por isso as janelas de S_lc* medem o efeito do pose graph, não o do tracking. As janelas de tracking genuínas são as do S_nolc (D1-D3), ver abaixo.", ""]
for k in ("S_lc1", "S_lc2"):
    first = int(np.argmax(dev[k] > 1.0)) if (dev[k] > 1.0).any() else -1
    lines.append(f"{k}: erro de posição final {pos_err[k][n-1]:.1f} m (nolc {pos_err['S_nolc'][n-1]:.1f} m); primeiro frame com |pose_LC - pose_noLC| > 1 m: {first}"
                 + (f" (d_GT={d[first]:.0f} m)" if first >= 0 else ""))
    bad = (S[k][0] > 2.0) & (S[k][0] > 2 * np.nan_to_num(S["S_nolc"][0], nan=1e9) * 0 + 2 * S["S_nolc"][0])
    for a, b in windows(np.nan_to_num(bad, nan=False)): lines.append(f"  janela segmento-100m com erro T>2 % e >2x noLC: frames {a}-{b} (d={d[a]:.0f}-{d[b]:.0f} m), máx {np.nanmax(S[k][0][a:b+1]):.1f} %")
    jump = np.r_[0, np.linalg.norm(np.diff(P[k][:n, :3, 3], axis=0), axis=1) - np.linalg.norm(np.diff(GT[:n, :3, 3], axis=0), axis=1)]
    big = np.argsort(-np.abs(jump))[:8]
    lines.append("  maiores saltos de posição entre frames consecutivos (|passo_est - passo_GT|, m): " + ", ".join(f"f{int(i)}:{jump[i]:+.1f}" for i in sorted(big)))
lines += ["", "Erro de segmento 100 m do noLC: média T %.2f %% R %.3f; máx T %.2f %%" % (np.nanmean(S["S_nolc"][0]), np.nanmean(S["S_nolc"][1]), np.nanmax(S["S_nolc"][0])), ""]
for k in ("S_lc1", "S_lc2"):
    lines.append(f"{k}: [PGO] eventos (stdout):")
    log = (R / ("S_run1" if k == "S_lc1" else "S_run2") / "logs/stdout_00.log").read_text(errors="ignore").splitlines()
    ev = [l for l in log if re.search(r"PGO\] (accepted|launching|promoting|integrat|optimiz|applied)|Lost track|optimization", l)]
    lines += ["  " + l[:160] for l in ev[:40]]; lines.append(f"  ... ({len(ev)} linhas relevantes; Lost track: {sum('Lost track' in l for l in log)})")
(OUT / "diag_seq00_critical_windows.txt").write_text("\n".join(lines) + "\n"); print("\n".join(lines))
