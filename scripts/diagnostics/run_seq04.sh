#!/usr/bin/env bash
# Diagnostics seq 04: S and the 6 weighted variants (no loop closure; seq 04 has no loops anyway) with the instrumented build (edl4p):
# per-frame tracking CSV (iterations, valid/inlier/outlier counts, residuals) + ICP residual dump at every frame (GT reference and estimated increment).
set -u
cd "$(dirname "$0")/../.."
R=/home/antonio/edl_icp_local/diag04; ML=/home/antonio/edl_icp_local; C=$(pwd)/configs/suma; IMG=semantic_suma:edl4p
export TRACK_DIAG=1 REF_DIR=$ML/ref_incr ICP_EVERY=1
run() { # name cfg multdir
  export ICP_DUMP_ROOT=$R/$1/dump; mkdir -p $ICP_DUMP_ROOT
  if [ -n "$3" ]; then MULT_MOUNT=$3 bash scripts/p4_run_suma.sh $2 $R/$1 $IMG 04; else bash scripts/p4_run_suma.sh $2 $R/$1 $IMG 04; fi
}
run S $C/S_nolc.xml ""
for spec in "KA:$ML/mult/A" "KB:$ML/mult/B" "CA:$ML/mult_cal/A" "CB:$ML/mult_cal/B" "PA:$ML/mult_p4s/A" "PB:$ML/mult_p4s/B"; do
  run ${spec%%:*} $C/S_mult_nolc.xml ${spec#*:}
done
touch /home/antonio/workspace/partilha_remota/edl_icp/experiments/p4_logs/DIAG04_DONE
