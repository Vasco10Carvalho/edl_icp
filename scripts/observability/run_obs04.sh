#!/usr/bin/env bash
# Part 1: seq 04, S + KA KB CA CB PA PB (no loop closure), instrumented build with model-normal dump (SUMA_DUMP_ICP_NORMALS) + tracking CSV + ICP residual dump.
# usage: run_obs04.sh <image>   -> /home/antonio/edl_icp_local/obs04/<cfg>
set -u
cd "$(dirname "$0")/../.."
IMG=${1:-semantic_suma:edl4o}; R=/home/antonio/edl_icp_local/obs04; ML=/home/antonio/edl_icp_local; C=$(pwd)/configs/suma
export TRACK_DIAG=1 DUMP_NORMALS=1 REF_DIR=$ML/ref_incr ICP_EVERY=1
run() { export ICP_DUMP_ROOT=$R/$1/dump; mkdir -p $ICP_DUMP_ROOT
  if [ -n "$3" ]; then MULT_MOUNT=$3 bash scripts/p4_run_suma.sh $2 $R/$1 $IMG 04; else bash scripts/p4_run_suma.sh $2 $R/$1 $IMG 04; fi; }
run S $C/S_nolc.xml ""
if ! cmp -s $R/S/poses/04.txt $ML/suma_runs/nolc_S_r1/poses/04.txt; then echo "STOP: instrumented S differs from uninstrumented"; touch experiments/p4_logs/OBS04_NOTIDENTICAL; exit 1; fi
echo "S identical to uninstrumented"
for spec in "KA:$ML/mult/A" "KB:$ML/mult/B" "CA:$ML/mult_cal/A" "CB:$ML/mult_cal/B" "PA:$ML/mult_p4s/A" "PB:$ML/mult_p4s/B"; do run ${spec%%:*} $C/S_mult_nolc.xml ${spec#*:}; done
touch experiments/p4_logs/OBS04_DONE
