#!/usr/bin/env bash
# S+sem combined (w = 0.5 w_S + 0.5 w_sem), WITH loop closure (S_mult.xml), image edl4s, SUMA_COMBINE_WITH_S=1.
# usage: s_combined_run.sh stage06 | full [cfg ...]     (cfg in KA KB CA CB PA PB; default order below)
# Out: /home/antonio/edl_icp_local/s_comb_runs/SC_<cfg>/poses/<seq>.txt (06 from stage06 is reused by `full`).
set -u
cd "$(dirname "$0")/.."
IMG=semantic_suma:edl4s; R=/home/antonio/edl_icp_local/s_comb_runs; ML=/home/antonio/edl_icp_local; C=$(pwd)/configs/suma; L=experiments/p4_logs
D=/home/antonio/workspace/partilha_remota/datasets/kitti_odometry/dataset/sequences
declare -A MD=( [KA]=$ML/mult/A [KB]=$ML/mult/B [CA]=$ML/mult_cal/A [CB]=$ML/mult_cal/B [PA]=$ML/mult_p4s/A [PB]=$ML/mult_p4s/B )
mode=$1; shift
if [ "$mode" = stage06 ]; then CFGS=(KA KB CA CB PA PB); SEQS=(06); else CFGS=("${@:-KA KB PA PB CA CB}"); [ $# -eq 0 ] && CFGS=(KA KB PA PB CA CB); SEQS=(01 02 03 04 05 06 07 08 09 10); fi
for cfg in "${CFGS[@]}"; do for seq in "${SEQS[@]}"; do
  n=$(ls $D/$seq/velodyne | wc -l)
  while [ "$(ls ${MD[$cfg]}/$seq 2>/dev/null | grep -c '\.mult$')" -lt "$n" ]; do sleep 60; done   # wait for multipliers
  SUMA_COMBINE_WITH_S=1 COMBINE_ENV=1 MULT_MOUNT=${MD[$cfg]} bash scripts/p4_run_suma.sh $C/S_mult.xml $R/SC_$cfg $IMG $seq
  p=$(wc -l < $R/SC_$cfg/poses/$seq.txt 2>/dev/null || echo 0)
  if [ "$p" -lt "$n" ]; then echo "CATASTROPHIC: $cfg $seq poses=$p of $n" | tee -a $L/SCOMB_ABORT; exit 1; fi
  echo "$cfg $seq lost_track=$(grep -c -i 'lost track' $R/SC_$cfg/logs/stdout_$seq.log) nan=$(grep -c -i 'nan' $R/SC_$cfg/logs/stdout_$seq.log)" >> $L/scomb_runs_summary.txt
done; done
touch $L/SCOMB_${mode}_DONE
