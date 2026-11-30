"""Phase 4: evaluate SuMa++ runs (devkit = main, legacy = secondary). Order: translation % | rotation deg/100m.
Usage: python scripts/p4_eval.py <out.json> <name>=<run_dir> [<name>=<run_dir> ...]   (run_dir has poses/NN.txt)
Prints per-sequence tables, 11-sequence means and, for names sharing a prefix before '#', the run-to-run spread."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import p4a_eval_saved as E

if __name__ == "__main__":
    out = Path(sys.argv[1]); runs = dict(a.split("=", 1) for a in sys.argv[2:])
    leg = E.load_legacy(); res = {}
    for name, d in runs.items():
        r = {}
        for s in E.SEQS:
            p = Path(d) / "poses" / f"{s}.txt"
            if p.exists() and p.stat().st_size > 0:
                r[s] = {"devkit": E.eval_devkit(E.GT / f"{s}.txt", p), "legacy": E.eval_legacy(leg, E.GT / f"{s}.txt", p)}
        res[name] = r
    json.dump(res, open(out, "w"), indent=1)
    for name, r in res.items():
        print(f"\n## {name}  ({len(r)} seq)  translation % | rotation deg/100m\n| seq | devkit | legacy |\n|---|---|---|")
        for s, v in r.items():
            print(f"| {s} | {v['devkit'][0]:.3f} \\| {v['devkit'][1]:.3f} | {v['legacy'][0]:.3f} \\| {v['legacy'][1]:.3f} |")
        if r:
            m = {k: np.mean([v[k] for v in r.values()], axis=0) for k in ("devkit", "legacy")}
            print(f"| **mean** | {m['devkit'][0]:.4f} \\| {m['devkit'][1]:.4f} | {m['legacy'][0]:.4f} \\| {m['legacy'][1]:.4f} |")
