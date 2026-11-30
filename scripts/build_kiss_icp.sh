#!/usr/bin/env bash
# Offline editable build of the project copy of KISS-ICP into edl_icp/.venv.
# Eigen/Sophus/TBB come from system packages; robin-map comes from a local source cache
# (no network access to GitHub). Build dir lives on local disk (NFS is slow).
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/paths.sh"
unset PYTHONPATH  # ROS python paths must not leak into the venv
P=$EDL_ROOT
L=$EDL_WORK
TESSIL=${TESSIL_DIR:?set TESSIL_DIR (robin-map sources) in paths.local.env}
PIP=$L/.venv/bin/pip
$PIP install "scikit-build-core<0.8" pyproject_metadata pathspec pybind11 ninja cmake natsort numpy pydantic pydantic-settings pyquaternion rich tqdm "typer>=0.6" scipy pyyaml matplotlib
export CMAKE_ARGS="-DFETCHCONTENT_SOURCE_DIR_TESSIL=$TESSIL -DFETCHCONTENT_FULLY_DISCONNECTED=ON -DSophus_DIR=/opt/ros/jazzy/share/sophus/cmake -DEigen3_DIR=/usr/share/eigen3/cmake -DTBB_DIR=/usr/lib/x86_64-linux-gnu/cmake/TBB"
export PATH=$L/.venv/bin:$PATH
$PIP install --no-build-isolation -ve $P/third_party/kiss-icp/python/ \
  -Cbuild-dir=$L/build/kiss_icp
