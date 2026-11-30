#!/usr/bin/env python3
"""
Avaliação completa do SuMa++ replicando as métricas do paper KITTI.
Calcula translational error (%) e rotational error (deg/100m)
para segmentos de 100m a 800m, tal como o benchmark oficial KITTI.

SEM correcção SO(3) — usa as poses originais do SuMa++ sem modificação.

Uso:
    python3 evaluate_suma_pure.py
"""

import numpy as np
import json
from pathlib import Path

# ─── CONFIGURAÇÃO ────────────────────────────────────────────────────────────

HOME = Path.home()
EVAL_DIR = HOME / "SuMa++2204/evaluation"
import sys as _sys; _sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src")); from edl_icp.paths import KITTI_ROOT
GT_DIR = (KITTI_ROOT / "poses")
RESULTS_DIR = EVAL_DIR / "final_results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Sequências disponíveis (adiciona à medida que correres mais)
SEQUENCES = ["00", "01", "02", "03", "04", "05", "06"]

# Segmentos usados no benchmark KITTI oficial (metros)
SEGMENT_LENGTHS = [100, 200, 300, 400, 500, 600, 700, 800]

# Valores do paper SuMa++ (Chen et al. IROS 2019)
# Tabela original do paper — formato: (trans_error_%, rot_error_deg_per_100m)
# Fonte: Tabela I do paper — "relative rotational error (deg/100m) / relative translational error (%)"
# Sequências com * têm loop closures: 00*, 02*, 05*, 06*, 07*, 08*, 09*
PAPER_RESULTS = {
    "00": (0.64, 0.22),  # loop closure
    "01": (1.60, 0.46),
    "02": (1.00, 0.37),
    "03": (0.67, 0.46),
    "04": (0.37, 0.26),
    "05": (0.40, 0.20),  # loop closure
    "06": (0.46, 0.21),  # loop closure
    "07": (0.34, 0.19),  # loop closure
    "08": (1.10, 0.35),  # loop closure
    "09": (0.47, 0.23),  # loop closure
    "10": (0.66, 0.28),
}

# ─── FUNÇÕES ─────────────────────────────────────────────────────────────────

def load_poses(filepath):
    """Carrega poses no formato KITTI (N x 12) e converte para matrizes 4x4.
    SEM qualquer modificação às matrizes de rotação."""
    poses = []
    with open(filepath, 'r') as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            vals = list(map(float, line.split()))
            if len(vals) != 12:
                print(f"  [AVISO] Linha {i+1} tem {len(vals)} valores, esperado 12 — ignorada")
                continue
            T = np.eye(4)
            T[:3, :] = np.array(vals).reshape(3, 4)
            poses.append(T)
    return poses


def compute_path_length(poses):
    """Calcula distância acumulada ao longo da trajectória."""
    distances = [0.0]
    for i in range(1, len(poses)):
        dt = poses[i][:3, 3] - poses[i-1][:3, 3]
        distances.append(distances[-1] + np.linalg.norm(dt))
    return np.array(distances)


def rotation_angle(R):
    """Calcula o ângulo de rotação de uma matriz R (em graus).
    Robusto a pequenos erros numéricos."""
    trace = np.trace(R)
    # Clamp para evitar erros numéricos no arccos
    cos_angle = np.clip((trace - 1.0) / 2.0, -1.0, 1.0)
    return np.degrees(np.arccos(cos_angle))


def compute_relative_error(poses_gt, poses_est, segment_length, step=10):
    """
    Calcula translational e rotational error para um dado comprimento de segmento.
    Replica a metodologia do benchmark KITTI oficial.
    """
    distances = compute_path_length(poses_gt)
    trans_errors = []
    rot_errors = []

    for i in range(0, len(poses_gt) - 1, step):
        target_dist = distances[i] + segment_length
        diffs = np.abs(distances - target_dist)
        j = int(np.argmin(diffs))

        if j <= i:
            continue
        actual_length = distances[j] - distances[i]
        if actual_length < segment_length * 0.8:
            continue

        # Pose relativa ground truth
        delta_gt = np.linalg.inv(poses_gt[i]) @ poses_gt[j]

        # Pose relativa estimada
        delta_est = np.linalg.inv(poses_est[i]) @ poses_est[j]

        # Erro
        error = np.linalg.inv(delta_gt) @ delta_est

        # Translational error (%)
        trans_err = np.linalg.norm(error[:3, 3]) / actual_length * 100
        trans_errors.append(trans_err)

        # Rotational error (deg/100m)
        rot_err = rotation_angle(error[:3, :3]) / actual_length * 100
        rot_errors.append(rot_err)

    if not trans_errors:
        return None, None

    return np.mean(trans_errors), np.mean(rot_errors)


def evaluate_sequence(seq):
    """Avalia uma sequência completa com todos os segmentos KITTI."""
    print(f"\n{'='*60}")
    print(f"  Sequência {seq}")
    print(f"{'='*60}")

    gt_path = GT_DIR / f"{seq}.txt"
    est_path = EVAL_DIR / seq / f"{seq}_original.txt"

    if not gt_path.exists():
        print(f"  [ERRO] Ground truth não encontrado: {gt_path}")
        return None
    if not est_path.exists():
        print(f"  [ERRO] Poses estimadas não encontradas: {est_path}")
        print(f"  Certifica-te que copiaste o ficheiro original do Docker:")
        print(f"  docker cp suma_run:/catkin_ws/results/poses/{seq}/{seq}.txt ~/SuMa++2204/evaluation/{seq}/{seq}_original.txt")
        return None

    poses_gt = load_poses(gt_path)
    poses_est = load_poses(est_path)

    print(f"  Ground truth : {len(poses_gt)} poses")
    print(f"  Estimadas    : {len(poses_est)} poses")
    print(f"  Ficheiro     : {est_path.name} (sem modificações)")

    if len(poses_gt) != len(poses_est):
        print(f"  [AVISO] Número de poses diferente!")
        min_len = min(len(poses_gt), len(poses_est))
        poses_gt = poses_gt[:min_len]
        poses_est = poses_est[:min_len]

    print(f"\n  {'Segmento':>10} {'Trans (%)':>12} {'Rot (deg/100m)':>16}")
    print(f"  {'-'*42}")

    all_trans = []
    all_rot = []

    for seg_len in SEGMENT_LENGTHS:
        t_err, r_err = compute_relative_error(poses_gt, poses_est, seg_len)
        if t_err is not None:
            print(f"  {seg_len:>8}m   {t_err:>10.4f}%   {r_err:>14.4f}")
            all_trans.append(t_err)
            all_rot.append(r_err)
        else:
            print(f"  {seg_len:>8}m   {'N/A':>10}   {'N/A':>14}")

    if not all_trans:
        print("  [ERRO] Não foi possível calcular erros.")
        return None

    mean_trans = np.mean(all_trans)
    mean_rot = np.mean(all_rot)

    print(f"  {'-'*42}")
    print(f"  {'MÉDIA':>10}   {mean_trans:>10.4f}%   {mean_rot:>14.4f}")

    if seq in PAPER_RESULTS:
        paper_t, paper_r = PAPER_RESULTS[seq]
        print(f"\n  Comparação com o paper:")
        print(f"  {'':>12} {'Trans (%)':>10}   {'Rot (deg/100m)':>14}")
        print(f"  {'Nosso':>12} {mean_trans:>10.4f}   {mean_rot:>14.4f}")
        print(f"  {'Paper':>12} {paper_t:>10.4f}   {paper_r:>14.4f}")
        diff_t = mean_trans - paper_t
        diff_r = mean_rot - paper_r
        better_t = "✓ melhor" if diff_t < 0 else "✗ pior"
        better_r = "✓ melhor" if diff_r < 0 else "✗ pior"
        print(f"  {'Diferença':>12} {diff_t:>+10.4f}   {diff_r:>+14.4f}   trans: {better_t} / rot: {better_r}")

    return {
        "sequence": seq,
        "n_poses": len(poses_gt),
        "poses_file": str(est_path.name),
        "so3_correction": False,
        "mean_trans_error_pct": float(mean_trans),
        "mean_rot_error_deg_100m": float(mean_rot),
        "per_segment": {
            str(seg): {"trans_pct": float(t), "rot_deg_100m": float(r)}
            for seg, t, r in zip(SEGMENT_LENGTHS, all_trans, all_rot)
        }
    }


def print_final_summary(results):
    """Imprime tabela resumo final."""
    print(f"\n{'='*72}")
    print("  RESUMO FINAL — Comparação com SuMa++ (Chen et al. IROS 2019)")
    print(f"{'='*72}")
    print(f"  {'Seq':>4}  {'Nosso Trans%':>13}  {'Paper Trans%':>13}  {'Nosso Rot':>10}  {'Paper Rot':>10}")
    print(f"  {'-'*62}")

    our_trans_all = []
    our_rot_all = []

    for r in results:
        if r is None:
            continue
        seq = r["sequence"]
        our_t = r["mean_trans_error_pct"]
        our_r = r["mean_rot_error_deg_100m"]
        our_trans_all.append(our_t)
        our_rot_all.append(our_r)

        paper_t, paper_r = PAPER_RESULTS.get(seq, (None, None))
        paper_t_str = f"{paper_t:.4f}%" if paper_t else "   N/A"
        paper_r_str = f"{paper_r:.4f}" if paper_r else "   N/A"
        print(f"  {seq:>4}  {our_t:>12.4f}%  {paper_t_str:>13}  {our_r:>9.4f}°  {paper_r_str:>10}")

    if our_trans_all:
        print(f"  {'-'*62}")
        print(f"  {'MÉDIA':>4}  {np.mean(our_trans_all):>12.4f}%  {'':>13}  {np.mean(our_rot_all):>9.4f}°")

    print(f"{'='*72}\n")


def save_results(results):
    """Guarda resultados em JSON."""
    output = {
        "method": "SuMa++",
        "dataset": "SemanticKITTI",
        "note": "Poses originais sem correcção SO(3)",
        "evaluation_segments_m": SEGMENT_LENGTHS,
        "sequences": results
    }
    out_path = RESULTS_DIR / "evaluation_results_pure.json"
    with open(out_path, 'w') as f:
        json.dump(output, f, indent=2)
    print(f"  Resultados guardados em: {out_path}")


# ─── MAIN ────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("\nSuMa++ Evaluation (PURE) — KITTI Odometry Benchmark")
    print("Sem correcção SO(3) — poses originais do SuMa++")
    print("Replicando metodologia de Chen et al. IROS 2019\n")

    results = []
    for seq in SEQUENCES:
        result = evaluate_sequence(seq)
        results.append(result)

    valid = [r for r in results if r is not None]
    if valid:
        print_final_summary(valid)
        save_results(valid)

    print("Para adicionar mais sequências:")
    print("  1. Corre o visualizer para a sequência desejada")
    print("  2. Guarda as poses e copia do Docker:")
    print("     docker cp suma_run:/catkin_ws/results/poses/01/01.txt ~/SuMa++2204/evaluation/01/01_original.txt")
    print("  3. Adiciona o número à lista SEQUENCES no topo do script")
    print("  4. Corre novamente: python3 evaluate_suma_pure.py\n")
