"""Machine-specific paths, read from the environment or from <repo>/paths.local.env (not versioned).

KITTI_ROOT : KITTI odometry 'dataset' dir (sequences/, poses/)
WORK_DIR   : local work dir (SuMa++ runs, ICP dumps, multipliers, training data)   [env: EDL_WORK]
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _load():
    f = ROOT / "paths.local.env"
    vals = {}
    if f.exists():
        for line in f.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1); vals[k.strip()] = v.strip()
    vals.update({k: v for k, v in os.environ.items() if v})  # environment wins over the file
    return vals


_V = _load()


def get(name, default=None):
    if name in _V: return _V[name]
    if default is not None: return default
    raise RuntimeError(f"{name} is not set: define it in {ROOT / 'paths.local.env'} (see paths.example.env) or in the environment")


KITTI_ROOT = Path(get("KITTI_ROOT"))
WORK_DIR = Path(get("EDL_WORK"))
