#!/usr/bin/env bash
# Diagnostics seq 00: S original (loop closure ON, as in the reference where it fails) with the per-frame tracking CSV. Poses vs the reference runs
# (S_run1/S_run2 fail with 14.8 %, nolc 0.78 %).
set -u
cd "$(dirname "$0")/../.."
export TRACK_DIAG=1
bash scripts/p4_run_suma.sh $(pwd)/configs/suma/S.xml /home/antonio/edl_icp_local/diag00/S_lc semantic_suma:edl4p 00
bash scripts/p4_run_suma.sh $(pwd)/configs/suma/S_nolc.xml /home/antonio/edl_icp_local/diag00/S_nolc semantic_suma:edl4p 00
touch /home/antonio/workspace/partilha_remota/edl_icp/experiments/p4_logs/DIAG00_DONE
