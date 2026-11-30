#!/usr/bin/env bash
# Phase 4 point 2: after the extraction run, build the SuMa++ dataset, train A and B per fold (Phase 3 hyper-parameters, seed 0),
# generate multipliers for 04 06 07 09 and rerun the pilot for S+A and S+B with the SuMa++-trained models.
set -u
source "$(dirname "${BASH_SOURCE[0]}")/paths.sh"
cd "$(dirname "$0")/.."
R=$EDL_WORK/suma_runs; IMG=semantic_suma:edl4m; C=$(pwd)/configs/suma; M=$EDL_WORK/mult_p4s; L=experiments/p4_logs
while [ ! -f $L/EXTRACT_DONE ]; do sleep 60; done
python scripts/p4_build_dataset.py --workers 8 > $L/dataset.log 2>&1
touch $L/DATASET_DONE
for f in F1 F2 F3 F4; do python scripts/p4_train_fold.py --fold $f --threads 4 --date 2026-11-26 > $L/train_p4s_$f.log 2>&1 & done
wait
touch $L/TRAIN_DONE
for v in A B; do
  python scripts/p4_make_mult.py $v --seqs 04 06 07 09 --workers 8 --ckpt-fmt "experiments/2026-11-26_p4s_{fold}_{variant}/model.pt" --out $M > $L/mult_p4s_$v.log 2>&1
done
touch $L/MULT_P4S_DONE
for pass in 1 2; do for seq in 04 06 07 09; do for var in A B; do
  MULT_MOUNT=$M/$var bash scripts/p4_run_suma.sh $C/S_mult.xml $R/S+${var}p4s $IMG $seq
done; done; done
touch $L/POINT2_DONE
