#!/usr/bin/env bash
# Sanity 1: flag off -> PA seq 04 identical to previous pilot run. Sanity 2: combine ON with m==1 (@ones) -> identical to pure S (seq 04).
set -u
source "$(dirname "${BASH_SOURCE[0]}")/paths.sh"
cd "$(dirname "$0")/.."
IMG=semantic_suma:edl4s; R=$EDL_WORK/s_comb_runs; ML=$EDL_WORK; C=$(pwd)/configs/suma; L=experiments/p4_logs
OUT=experiments/s_combined/sanity_raw.txt; : > $OUT
SUMA_COMBINE_WITH_S=0 COMBINE_ENV=1 MULT_MOUNT=$ML/mult_p4s/A bash scripts/p4_run_suma.sh $C/S_mult.xml $R/sanity_off_PA $IMG 04
cmp -s $R/sanity_off_PA/poses/04.txt experiments/2026-11-26_p4_point2/S+Ap4s/poses/04.txt && echo "S1 flag-off PA seq04 vs previous pilot: IDENTICAL" >> $OUT || echo "S1 flag-off PA seq04 vs previous pilot: DIFFERENT" >> $OUT
SUMA_COMBINE_WITH_S=1 COMBINE_ENV=1 bash scripts/p4_run_suma.sh $C/S_ones.xml $R/sanity_ones_on $IMG 04
cmp -s $R/sanity_ones_on/poses/04.txt experiments/2026-11-25_p4_baselines/S_run1/poses/04.txt && echo "S2 combine ON, m==1 vs pure S seq04: IDENTICAL" >> $OUT || echo "S2 combine ON, m==1 vs pure S seq04: DIFFERENT" >> $OUT
grep -h "S-COMBINE" $R/sanity_*/logs/stdout_04.log >> $OUT
touch $L/SCOMB_SANITY_DONE
