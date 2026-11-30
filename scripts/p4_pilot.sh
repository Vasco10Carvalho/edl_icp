#!/usr/bin/env bash
# Phase 4 pilot: S+A, S+B, G+A, G+B on 04 06 07 09 (one sequence per fold F4,F3,F2,F1; baselines bit-identical across runs there).
# Ordered by sequence so partial results are useful early. Pass 2 retries sequences killed by RUN_TIMEOUT.
set -u
source "$(dirname "${BASH_SOURCE[0]}")/paths.sh"
cd "$(dirname "$0")/.."
R=$EDL_WORK/suma_runs; IMG=semantic_suma:edl4m; C=$(pwd)/configs/suma; M=$EDL_WORK/mult
for pass in 1 2; do for seq in 04 06 07 09; do for base in S G; do for var in A B; do
  MULT_MOUNT=$M/$var bash scripts/p4_run_suma.sh $C/${base}_mult.xml $R/${base}+${var} $IMG $seq
done; done; done; done
touch experiments/p4_logs/PILOT_DONE
