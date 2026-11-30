"""Part 1: forward-direction weight fraction with the REAL model normals vs the PCA approximation, seq 04, 7 configurations.
w_frac_x = sum_i w_i n_x,i^2 / sum_i w_i over the inlier correspondences at the final increment (dump flag&8). w = huber(|r|)*m (m from the .mult; C_semantic not in the dump).
PCA: normals of the data points (20 NN PCA, as in diag_seq04). model: n of the associated model pixel (SUMA_DUMP_ICP_NORMALS), model frame (~ sensor frame, x forward).
Outputs: experiments/observability_study/{seq04_normals_comparison.csv, seq04_spearman.md}.  usage: analyze_normals.py <obs04 dir> [out_prefix]"""
import sys, csv
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import spearmanr
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / "scripts")); import eval_kitti as K
R = Path(sys.argv[1] if len(sys.argv) > 1 else "/home/antonio/edl_icp_local/obs04"); OUT = ROOT / "experiments/observability_study"
ML = Path("/home/antonio/edl_icp_local"); DATA = Path("/home/antonio/workspace/partilha_remota/datasets/kitti_odometry/dataset/sequences/04")
MULT = {"KA": ML / "mult/A", "KB": ML / "mult/B", "CA": ML / "mult_cal/A", "CB": ML / "mult_cal/B", "PA": ML / "mult_p4s/A", "PB": ML / "mult_p4s/B"}
REC = np.dtype([("xyz", "<f4", 3), ("rr", "<f4"), ("dr", "<f4"), ("cr", "<f4"), ("re", "<f4"), ("de", "<f4"), ("ce", "<f4"), ("flags", "u1"), ("label", "u1"), ("pad", "<u2")])
GT = K.load("/home/antonio/workspace/partilha_remota/datasets/kitti_odometry/dataset/poses/04.txt")
cfgs = [c for c in ["S", "KA", "KB", "CA", "CB", "PA", "PB"] if (R / c / "dump/04").exists()]
rows = []
for cfg in cfgs:
    for f in sorted((R / cfg / "dump/04").glob("*.icp")):
        k = int(f.stem); a = np.fromfile(f, dtype=REC); n6 = np.fromfile(f.with_suffix(".nrm"), dtype=np.float32).reshape(-1, 6); assert len(n6) == len(a), (cfg, k)
        sel = (a["flags"] & 8) > 0; a, n6 = a[sel], n6[sel]
        if len(a) < 100: continue
        scan = np.fromfile(DATA / "velodyne" / f"{k:06d}.bin", dtype=np.float32).reshape(-1, 4)[:, :3]; tree = cKDTree(scan)
        d, idx = tree.query(a["xyz"], workers=4); ok = d < 1e-4; a, n6, idx = a[ok], n6[ok], idx[ok]
        m = np.ones(len(a), np.float32) if cfg == "S" else np.fromfile(MULT[cfg] / "04" / f"{k:06d}.mult", dtype=np.float32)[idx]
        w = np.minimum(1.0, 0.5 / np.maximum(np.abs(a["re"]), 1e-9)) * m
        nm = n6[:, 3:6].astype(np.float64); nm /= np.maximum(np.linalg.norm(nm, axis=1, keepdims=True), 1e-9)
        _, nb = tree.query(a["xyz"], k=20, workers=4); Q = scan[nb].astype(np.float64); Q -= Q.mean(1, keepdims=True)
        npca = np.linalg.eigh(np.einsum("nki,nkj->nij", Q, Q))[1][:, :, 0]
        fp = (w * npca[:, 0] ** 2).sum() / w.sum(); fm = (w * nm[:, 0] ** 2).sum() / w.sum()
        rows.append((cfg, k, fp, fm, fm - fp, float((nm * npca).sum(1).__abs__().mean())))
OUT.mkdir(parents=True, exist_ok=True)
pre = sys.argv[2] if len(sys.argv) > 2 else "seq04"
with open(OUT / f"{pre}_normals_comparison.csv", "w", newline="") as fh:
    w_ = csv.writer(fh); w_.writerow(["variant", "frame", "w_frac_x_pca", "w_frac_x_model", "delta", "mean_abs_cos_pca_vs_model"]); w_.writerows(rows)
terr = {c: K.kitti_rpe(GT, K.load(R / c / "poses/04.txt"))[0] for c in cfgs}
agg = {c: (np.mean([r[2] for r in rows if r[0] == c]), np.mean([r[3] for r in rows if r[0] == c])) for c in cfgs}
cosm = np.mean([r[5] for r in rows])
rp = spearmanr([agg[c][0] for c in cfgs], [terr[c] for c in cfgs]).correlation; rm = spearmanr([agg[c][1] for c in cfgs], [terr[c] for c in cfgs]).correlation
lines = [f"| variante | w_frac_x PCA | w_frac_x modelo | relativo a S (modelo) | erro translação 04 (devkit, %) |", "|---|---|---|---|---|"]
for c in cfgs: lines.append(f"| {c} | {agg[c][0]:.4f} | {agg[c][1]:.4f} | {100*(agg[c][1]/agg['S'][1]-1):+.0f} % | {terr[c]:.3f} |")
txt = f"""# Spearman: fração de peso em x vs erro de translação (seq 04, n={len(cfgs)})

{chr(10).join(lines)}

- Spearman (PCA): **{rp:+.3f}**
- Spearman (normais do modelo): **{rm:+.3f}**
- Diferença (modelo − PCA): {rm - rp:+.3f}
- |cos| médio entre normal PCA e normal do modelo: {cosm:.3f}

Interpretação: {'com as normais reais do ICP a associação mantém-se' if abs(rm) > 0.8 else 'com as normais reais do ICP a associação enfraquece'} (|ρ| {'>' if abs(rm) > 0.8 else '≤'} 0.8).
"""
(OUT / f"{pre}_spearman.md").write_text(txt); print(txt)
