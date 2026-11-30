"""Collect experiments/*/metrics.json into per-block tables (mean over shifted cold starts + the canonical start)."""
import glob, json, re, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
R = {}
for f in glob.glob(str(ROOT / "experiments/*/metrics.json")):
    m = json.load(open(f)); n = m["name"]
    mm = re.match(r"^(val|test)(off(-?\d+))?_(.+)$", n) or re.match(r"^(val|test)off(\d+)_(.+)$", n)
    mt = re.match(r"^(val|test)(?:off(-?\d+))?_(.+)$", n)
    if not mt: continue
    blk, off, w = mt.group(1), mt.group(2), mt.group(3)
    R.setdefault((blk, w), {})[off or "0"] = (m["trans_pct"], m["rot_deg_per_100m"], m["tracking_failures"], m["ms_per_frame_total"], m["ms_per_frame_weights"])
order = ["none", "table", "lambda_v1", "lambda_v2", "A", "B", "C", "Tp", "Ap", "Bp", "Cp", "Trn", "Arn", "Crn"]
for blk in ["val", "test"]:
    print(f"== {blk}")
    base = R.get((blk, "none"), {})
    for w in order:
        d = R.get((blk, w))
        if not d: continue
        c = d.get("0"); common = [o for o in d if o in base]
        dt = np.mean([d[o][0] - base[o][0] for o in common]) if common else float("nan")
        dr = np.mean([d[o][1] - base[o][1] for o in common]) if common else float("nan")
        wins_t = sum(d[o][0] < base[o][0] for o in common); wins_r = sum(d[o][1] < base[o][1] for o in common)
        print(f"{w:10s} canonical: {c[0]:.4f} % | {c[1]:.4f} deg/100m | fail {c[2]} || n_starts {len(common)}  mean delta vs baseline: trans {dt:+.4f}  rot {dr:+.4f} | better-than-baseline starts: trans {wins_t}/{len(common)} rot {wins_r}/{len(common)}" if c else f"{w}: no canonical run; {len(common)} shifted")
