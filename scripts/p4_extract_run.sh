#!/usr/bin/env bash
# Phase 4 point 2: run S (RangeNet online, edl4p = instrumented build) on 00-10 and dump, every 5th frame, the SuMa++ point-to-plane
# residual at the GT reference increment and at the estimated increment, per valid pixel (SurfelMapping::p4DumpResiduals).
set -u
source "$(dirname "${BASH_SOURCE[0]}")/paths.sh"
cd "$(dirname "$0")/.."
export ICP_DUMP_ROOT=$EDL_WORK/icp_dump REF_DIR=$EDL_WORK/ref_incr ICP_EVERY=5
R=$EDL_WORK/suma_runs
while ! docker image inspect semantic_suma:edl4p >/dev/null 2>&1; do sleep 30; done
for pass in 1 2; do
  bash scripts/p4_run_suma.sh "$(pwd)/configs/suma/S.xml" $R/extract_S semantic_suma:edl4p 04 06 07 09 01 03 05 08 10 02 00
done
touch experiments/p4_logs/EXTRACT_DONE
