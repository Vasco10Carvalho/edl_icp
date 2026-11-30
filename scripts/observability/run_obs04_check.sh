#!/usr/bin/env bash
# Seq 04 with the observability safeguard ON + model-normal dump, to recompute the x weight fraction. Poses must equal those of the pilot runs.
set -u
source "$(dirname "${BASH_SOURCE[0]}")/../paths.sh"
cd "$(dirname "$0")/../.."
IMG=semantic_suma:edl4o2; R=$EDL_WORK/obs04_obs; ML=$EDL_WORK; C=$(pwd)/configs/suma
export TRACK_DIAG=1 DUMP_NORMALS=1 REF_DIR=$ML/ref_incr ICP_EVERY=1 SUMA_OBS_VARIANT=1 OBS_ENV=1
for spec in "KA:$ML/mult/A" "KB:$ML/mult/B" "CA:$ML/mult_cal/A" "CB:$ML/mult_cal/B" "PA:$ML/mult_p4s/A" "PB:$ML/mult_p4s/B"; do
  export ICP_DUMP_ROOT=$R/${spec%%:*}/dump; mkdir -p $ICP_DUMP_ROOT
  MULT_MOUNT=${spec#*:} bash scripts/p4_run_suma.sh $C/S_mult_nolc.xml $R/${spec%%:*} $IMG 04
done
touch experiments/p4_logs/OBS04_CHECK_DONE
