#!/usr/bin/env bash
# Generate the C (recalibrated R_ref) and P (trained on SuMa++) multipliers for sequences 01 02 03 05 08 10 (04 06 07 09 already exist). Sharded by scan index.
set -u
source "$(dirname "${BASH_SOURCE[0]}")/paths.sh"
cd "$(dirname "$0")/.."
ML=$EDL_WORK; L=experiments/p4_logs
SEQS="02 08 05 01 10 03"
for v in A B; do
  python scripts/p4_make_mult.py $v --seqs $SEQS --workers 3 --shards 4 --ckpt-fmt "experiments/2026-11-26_p4_recal/{fold}_{variant}/model.pt" --out $ML/mult_cal > $L/scomb_gen_cal_$v.log 2>&1 &
  python scripts/p4_make_mult.py $v --seqs $SEQS --workers 3 --shards 4 --ckpt-fmt "experiments/2026-11-26_p4s_{fold}_{variant}/model.pt" --out $ML/mult_p4s > $L/scomb_gen_p4s_$v.log 2>&1 &
done
wait
touch $L/SCOMB_GEN_DONE
