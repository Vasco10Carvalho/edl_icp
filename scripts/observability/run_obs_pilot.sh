#!/usr/bin/env bash
# Part 2: A+obs / B+obs with the 3 networks (K, C, P), sequences 04 06 07 09, no loop closure (as the 8-variant table of section 12.1), one run each.
# Sanity first: tau_n=2.0 (impossible) must reproduce the plain variant bit for bit (PA, PB on seq 04).
set -u
source "$(dirname "${BASH_SOURCE[0]}")/../paths.sh"
cd "$(dirname "$0")/../.."
IMG=semantic_suma:edl4o2; R=$EDL_WORK/obs_runs; ML=$EDL_WORK; C=$(pwd)/configs/suma; L=experiments/p4_logs
SPEC=("KA:$ML/mult/A" "KB:$ML/mult/B" "CA:$ML/mult_cal/A" "CB:$ML/mult_cal/B" "PA:$ML/mult_p4s/A" "PB:$ML/mult_p4s/B")
if [ "${1:-}" = sanity ]; then
  for s in "PA:$ML/mult_p4s/A" "PB:$ML/mult_p4s/B"; do
    SUMA_OBS_VARIANT=1 SUMA_OBS_TAU_N=2.0 MULT_MOUNT=${s#*:} OBS_ENV=1 bash scripts/p4_run_suma.sh $C/S_mult_nolc.xml $R/sanity_${s%%:*} $IMG 04
    cmp -s $R/sanity_${s%%:*}/poses/04.txt $ML/suma_runs/nolc_${s%%:*}/poses/04.txt && echo "SANITY ${s%%:*}: identical" || { echo "SANITY ${s%%:*}: DIFFERENT"; touch $L/OBS_SANITY_FAIL; }
  done; touch $L/OBS_SANITY_DONE; exit 0
fi
for seq in 04 06 07 09; do for s in "${SPEC[@]}"; do
  SUMA_OBS_VARIANT=1 MULT_MOUNT=${s#*:} OBS_ENV=1 bash scripts/p4_run_suma.sh $C/S_mult_nolc.xml $R/obs_${s%%:*} $IMG $seq
done; done
touch $L/OBS_PILOT_DONE
