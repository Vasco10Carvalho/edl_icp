#!/usr/bin/env bash
# Phase 4 point 1: wait for the recalibration, regenerate multipliers (04 06 07 09) with the recalibrated checkpoints, rerun the pilot for S+A and S+B.
set -u
source "$(dirname "${BASH_SOURCE[0]}")/paths.sh"
cd "$(dirname "$0")/.."
R=$EDL_WORK/suma_runs; IMG=semantic_suma:edl4m; C=$(pwd)/configs/suma; M=$EDL_WORK/mult_cal
D=experiments/2026-11-26_p4_recal
while [ $(ls $D/recal_F*.json 2>/dev/null | wc -l) -lt 4 ]; do sleep 30; done
python - <<'PY'
import json, glob
out = {}
for f in sorted(glob.glob("experiments/2026-11-26_p4_recal/recal_F*.json")): out.update(json.load(open(f)))
json.dump(out, open("experiments/2026-11-26_p4_recal/recal.json", "w"), indent=1)
PY
for v in A B; do
  python scripts/p4_make_mult.py $v --seqs 04 06 07 09 --workers 4 --ckpt-fmt "experiments/2026-11-26_p4_recal/{fold}_{variant}/model.pt" --out $M > experiments/p4_logs/mult_cal_$v.log 2>&1
done
touch experiments/p4_logs/MULT_CAL_DONE
for pass in 1 2; do for seq in 04 06 07 09; do for var in A B; do
  MULT_MOUNT=$M/$var bash scripts/p4_run_suma.sh $C/S_mult.xml $R/S+${var}cal $IMG $seq
done; done; done
touch experiments/p4_logs/POINT1_DONE
