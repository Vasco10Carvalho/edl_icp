#!/bin/bash
# Phase 3 odometry: full sequences, cold start at frame 0. Usage: bash scripts/p3_run_odometry.sh <date> [parallel=6]
# variants: base (unmodified KISS-ICP), L (GM x lambda V2), A, B, Brn (model of the fold that EXCLUDES the sequence)
cd "$(dirname "$0")/.." || exit 1
SEED=${SEED:-0}; PFX=p3; [ "$SEED" != "0" ] && PFX=p3s$SEED
export EDL_DATE=$1
D=$1; P=${2:-6}; VARS=${3:-"base L A B Brn"}
DATA=/home/antonio/workspace/partilha_remota/datasets/kitti_odometry/dataset/sequences
fold_of() { python3 - "$1" <<'PY'
import sys, yaml
c = yaml.safe_load(open("configs/phase3.yaml"))["folds"]
print([f for f, ss in c.items() if sys.argv[1] in ss][0])
PY
}
jobs=()
for s in 02 08 05 09 10 03 01 06 07 00 04; do
  n=$(ls $DATA/$s/velodyne | wc -l); f=$(fold_of $s)
  for v in $VARS; do
    case $v in
      base) w=none;; L) w=lambda_v2;;
      A) w=model:experiments/${D}_${PFX}_${f}_A/model.pt;; B) w=model:experiments/${D}_${PFX}_${f}_B/model.pt;;
      Brn) w=model:experiments/${D}_${PFX}_${f}_B/model.pt@rn;;
    esac
    [ -f experiments/${D}_${PFX}_${v}_${s}/metrics.json ] && continue
    jobs+=("--sequence $s --start 0 --end $n --weights $w --name ${PFX}_${v}_${s}")
  done
done
printf '%s\n' "${jobs[@]}" | xargs -P "$P" -I{} bash -c 'env -u PYTHONPATH .venv/bin/python scripts/run_block.py {} 2>&1 | grep -E "trans .* %" '
