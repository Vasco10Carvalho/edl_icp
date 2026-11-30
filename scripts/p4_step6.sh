#!/usr/bin/env bash
# Phase 4 step 6: S+A, S+B, G+A, G+B once each on 01-10 (build edl4m, offline multipliers from Phase 3 seed 0). No SUMA_FAST_MODE.
# A sequence that hangs is killed by RUN_TIMEOUT and retried once in a second pass (skip logic via done_<seq>).
set -u
source "$(dirname "${BASH_SOURCE[0]}")/paths.sh"
cd "$(dirname "$0")/.."
R=$EDL_WORK/suma_runs; IMG=semantic_suma:edl4m; C=$(pwd)/configs/suma; M=$EDL_WORK/mult
for pass in 1 2; do
  for base in S G; do for var in A B; do
    MULT_MOUNT=$M/$var bash scripts/p4_run_suma.sh $C/${base}_mult.xml $R/${base}+${var} $IMG 01 02 03 04 05 06 07 08 09 10
  done; done
done
touch experiments/p4_logs/STEP6_DONE
