#!/usr/bin/env bash
# Phase 4 without loop closure (close-loops=false). usage: p4_nolc.sh <stream: S|G|P>
set -u
source "$(dirname "${BASH_SOURCE[0]}")/paths.sh"
cd "$(dirname "$0")/.."
R=$EDL_WORK/suma_runs; IMG=semantic_suma:edl4m; C=$(pwd)/configs/suma; L=experiments/p4_logs; ML=$EDL_WORK
case $1 in
  S|G)
    for run in 1; do bash scripts/p4_run_suma.sh $C/${1}_nolc.xml $R/nolc_${1}_r$run $IMG 01 02 03 04 05 06 07 08 09 10 00; done ;;
  P)
    for pass in 1; do for seq in 04 06 07 09; do
      for spec in "KA:$ML/mult/A" "KB:$ML/mult/B" "CA:$ML/mult_cal/A" "CB:$ML/mult_cal/B" "PA:$ML/mult_p4s/A" "PB:$ML/mult_p4s/B" "DA:$ML/mult_p4s_dn/A" "DB:$ML/mult_p4s_dn/B"; do
        MULT_MOUNT=${spec#*:} bash scripts/p4_run_suma.sh $C/S_mult_nolc.xml $R/nolc_${spec%%:*} $IMG $seq
      done; done; done ;;
esac
touch $L/NOLC_DONE_$1
