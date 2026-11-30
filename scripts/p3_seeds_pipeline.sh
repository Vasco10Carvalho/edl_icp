#!/bin/bash
# Seeds 1 and 2 for A and B (all folds), then full-sequence odometry for A, B, B-rn. Seed 0 results are not touched.
cd "$(dirname "$0")/.." || exit 1
D=2026-11-23; L=experiments/p3_seeds_logs; export EDL_DATE=$D
for seed in 1 2; do
  for f in F1 F2 F3 F4; do
    env -u PYTHONPATH .venv/bin/python scripts/p3_train_fold.py --fold $f --threads 4 --seed $seed --date $D > $L/train_s${seed}_$f.log 2>&1 &
  done
  wait
done
for seed in 1 2; do SEED=$seed bash scripts/p3_run_odometry.sh $D 8 "A B Brn" > $L/odo_s${seed}.log 2>&1; done
touch $L/DONE
