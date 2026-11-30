# Sourced by the bash scripts: sets EDL_ROOT (repo root) and loads the machine-specific paths.
# Paths come from the environment or from $EDL_ROOT/paths.local.env (not versioned; see paths.example.env).
EDL_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; export EDL_ROOT
if [[ -f "$EDL_ROOT/paths.local.env" ]]; then
  while IFS='=' read -r _k _v; do
    [[ -z "$_k" || "$_k" == \#* ]] && continue
    [[ -z "${!_k:-}" ]] && export "$_k=${_v}"   # environment wins over the file
  done < "$EDL_ROOT/paths.local.env"; unset _k _v
fi
: "${KITTI_ROOT:?set KITTI_ROOT (KITTI odometry 'dataset' dir, with sequences/ and poses/) in paths.local.env}"
: "${EDL_WORK:?set EDL_WORK (local work dir: runs, dumps, multipliers, datasets) in paths.local.env}"
export KITTI_ROOT EDL_WORK
export SUMA_MODELS="${SUMA_MODELS:-$EDL_WORK/suma_build/models}"
