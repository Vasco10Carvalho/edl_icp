"""Variant 'only lower': m' = min(m, 1) applied to the SuMa++-trained (point 2) multipliers.
Exact for A (clip(.,0.25,1.75) -> clip(.,0.25,1.0)) and for B (m_B = 1 + c_epi (m-1), c_epi >= 0 => min(m_B,1) = 1 + c_epi (min(m,1)-1))."""
import sys, numpy as np
from pathlib import Path
import sys as _sys; _sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src")); from edl_icp.paths import WORK_DIR
SRC = (WORK_DIR / "mult_p4s"); DST = (WORK_DIR / "mult_p4s_dn")
for v in "AB":
    for sd in sorted((SRC / v).iterdir()):
        o = DST / v / sd.name; o.mkdir(parents=True, exist_ok=True); s = n = 0.0
        for f in sorted(sd.glob("*.mult")):
            m = np.minimum(np.fromfile(f, dtype=np.float32), np.float32(1.0)); m.tofile(o / f.name); s += m.sum(); n += m.size
        print(v, sd.name, "mean %.4f" % (s / n), flush=True)
