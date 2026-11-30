#!/usr/bin/env bash
# Diagnostics seq 00: S original (loop closure ON, as in the reference where it fails) with the per-frame tracking CSV. Poses vs the reference runs
# (S_run1/S_run2 fail with 14.8 %, nolc 0.78 %).
set -u
source "$(dirname "${BASH_SOURCE[0]}")/../paths.sh"
cd "$(dirname "$0")/../.."
export TRACK_DIAG=1
bash scripts/p4_run_suma.sh $(pwd)/configs/suma/S.xml $EDL_WORK/diag00/S_lc semantic_suma:edl4p 00
bash scripts/p4_run_suma.sh $(pwd)/configs/suma/S_nolc.xml $EDL_WORK/diag00/S_nolc semantic_suma:edl4p 00
touch $EDL_ROOT/experiments/p4_logs/DIAG00_DONE
