#!/usr/bin/env bash
# Phase 4 step 2: S and G twice each on 00-10, interleaved (S1 G1 S2 G2). Same image, same mode (no SUMA_FAST_MODE).
set -u
source "$(dirname "${BASH_SOURCE[0]}")/paths.sh"
cd "$(dirname "$0")/.."
R=$EDL_WORK/suma_runs; IMG=semantic_suma:edl4
for rep in 1 2; do for v in S G; do
  bash scripts/p4_run_suma.sh "$(pwd)/configs/suma/$v.xml" "$R/${v}_run$rep" $IMG 00 01 02 03 04 05 06 07 08 09 10
done; done
touch experiments/p4_logs/BASELINES_DONE
