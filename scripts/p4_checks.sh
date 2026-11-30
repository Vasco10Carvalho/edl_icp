#!/usr/bin/env bash
# Phase 4 checks before the stop. (c) label dump (run separately on 04 06 07). m==1 on a subset of sequences where S and G
# were bit-identical between run1 and run2 (03 04 06 07 09), so any difference is a bug, not noise.
set -u
source "$(dirname "${BASH_SOURCE[0]}")/paths.sh"
cd "$(dirname "$0")/.."
R=$EDL_WORK/suma_runs; IMG=semantic_suma:edl4m; C=$(pwd)/configs/suma
while pgrep -f "[p]4_run_suma.sh" >/dev/null; do sleep 20; done   # wait for the dump run
for v in S G; do bash scripts/p4_run_suma.sh $C/${v}_ones.xml $R/${v}_ones $IMG 04 03 06 07 09; done
touch experiments/p4_logs/ONES_DONE
