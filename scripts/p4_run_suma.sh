#!/usr/bin/env bash
# Phase 4: run SuMa++ (docker, RangeNet online, real-time pace, NO SUMA_FAST_MODE) on KITTI sequences.
# usage: bash scripts/p4_run_suma.sh <config.xml> <out_dir> <image> <seq> [seq...]
# env:   MULT_MOUNT=<host dir with per-scan .mult files> (optional; mounted at /mult; requires a config with point_multiplier_dir)
set -euo pipefail
CFG="$1"; OUT="$2"; IMAGE="$3"; shift 3
DATA=/home/antonio/workspace/partilha_remota/datasets/kitti_odometry/dataset
MODELS=/home/antonio/edl_icp_local/suma_build/models
unset SUMA_FAST_MODE SUMA_PGO_SYNC SUMA_PGO_DIRECT
mkdir -p "$OUT/poses" "$OUT/logs" "$OUT/configs"
cp "$CFG" "$OUT/configs/config.xml"
for SEQ in "$@"; do
  if [[ -s "$OUT/poses/$SEQ.txt" && -f "$OUT/logs/done_$SEQ" ]]; then echo "skip $SEQ"; continue; fi
  EXTRA=(); [[ -n "${MULT_MOUNT:-}" ]] && EXTRA+=(-v "$MULT_MOUNT:/mult:ro")
  if [[ -n "${ICP_DUMP_ROOT:-}" ]]; then mkdir -p "$ICP_DUMP_ROOT/$SEQ"
    EXTRA+=(-v "$ICP_DUMP_ROOT/$SEQ:/icp:rw" -v "$REF_DIR:/ref:ro" -e SUMA_DUMP_ICP_DIR=/icp -e SUMA_REF_INCR_FILE=/ref/$SEQ.f64 -e SUMA_DUMP_ICP_EVERY="${ICP_EVERY:-5}"); fi
  [[ -n "${PGO_DUMP_DIR:-}" ]] && { mkdir -p "$PGO_DUMP_DIR"; EXTRA+=(-v "$PGO_DUMP_DIR:/pgo:rw" -e SUMA_PGO_DUMP_DIR=/pgo); }
  [[ -n "${DUMP_NORMALS:-}" ]] && EXTRA+=(-e SUMA_DUMP_ICP_NORMALS=1)
  [[ -n "${OBS_ENV:-}" ]] && for v in SUMA_OBS_VARIANT SUMA_OBS_TAU_N SUMA_OBS_TAU_W SUMA_OBS_W_FLOOR; do [[ -n "${!v:-}" ]] && EXTRA+=(-e "$v=${!v}"); done
  [[ -n "${COMBINE_ENV:-}" ]] && for v in SUMA_COMBINE_WITH_S SUMA_COMBINE_ALPHA; do [[ -n "${!v:-}" ]] && EXTRA+=(-e "$v=${!v}"); done
  [[ -n "${CONTAINER_NAME:-}" ]] && EXTRA+=(--name "$CONTAINER_NAME")
  [[ -n "${TRACK_DIAG:-}" ]] && EXTRA+=(-e SUMA_TRACKING_DIAGNOSTICS_PATH=/results/logs/tracking_$SEQ.csv)
  [[ -n "${DUMP_MOUNT:-}" ]] && EXTRA+=(-v "$DUMP_MOUNT:/dump:rw" -e SUMA_DUMP_LABELS_DIR=/dump)
  t0=$(date +%s)
  timeout -s TERM "${RUN_TIMEOUT:-5400}" docker run --rm --gpus all -e DISPLAY="$DISPLAY" -e QT_X11_NO_MITSHM=1 -v /tmp/.X11-unix:/tmp/.X11-unix:rw \
    -e XAUTHORITY=/tmp/.docker.xauth -v "${XAUTHORITY:-$HOME/.Xauthority}:/tmp/.docker.xauth:ro" \
    -e SUMA_AUTOPLAY=1 -e SUMA_AUTOEXIT_ON_DONE=1 \
    -e SUMA_SAVE_POSES_PATH=/results/poses/$SEQ.txt -e SUMA_SAVE_RUNTIME_PATH=/results/logs/runtime_$SEQ.txt \
    -v "$DATA:/data/kitti:ro" -v "$MODELS:/data/models:rw" -v "$(cd "$OUT" && pwd):/results:rw" \
    -v "$CFG:/catkin_ws/src/semantic_suma/config/default.xml:ro" "${EXTRA[@]}" \
    --net=host --ipc=host --privileged "$IMAGE" \
    bash -lc "cd /catkin_ws/src/semantic_suma/bin && ./visualizer /catkin_ws/src/semantic_suma/config/default.xml /data/kitti/sequences/$SEQ/velodyne/000000.bin" \
    > "$OUT/logs/stdout_$SEQ.log" 2>&1 || echo "seq $SEQ: docker exit $?" >> "$OUT/logs/errors.txt"
  docker run --rm -v "$OUT:/o" "$IMAGE" bash -lc "chown -R $(id -u):$(id -g) /o" >/dev/null 2>&1 || true
  [[ -n "${ICP_DUMP_ROOT:-}" ]] && docker run --rm -v "$ICP_DUMP_ROOT/$SEQ:/o" "$IMAGE" bash -lc "chown -R $(id -u):$(id -g) /o" >/dev/null 2>&1 || true
  n=$(wc -l < "$OUT/poses/$SEQ.txt" 2>/dev/null || echo 0)
  echo "seq $SEQ: poses=$n wall=$(( $(date +%s)-t0 )) s" | tee -a "$OUT/logs/summary.txt"
  [[ "$n" -gt 0 ]] && touch "$OUT/logs/done_$SEQ"
done
