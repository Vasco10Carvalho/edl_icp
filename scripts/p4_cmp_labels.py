"""Phase 4 check (c): labels RangeNet++ used online by SuMa++ (dumped via SUMA_DUMP_LABELS_DIR) vs dataset labels_rangenet/.
Usage: python scripts/p4_cmp_labels.py <dump_root> <seq:idx,idx,...> ...   -> % equal points (raw ids and 20-class ids)."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from edl_icp.semantics import _LUT
import sys as _sys; _sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src")); from edl_icp.paths import KITTI_ROOT
DATA = (KITTI_ROOT / "sequences")
if __name__ == "__main__":
    root = Path(sys.argv[1]); tot = eq_raw = eq_cls = 0; rows = []
    for spec in sys.argv[2:]:
        seq, idxs = spec.split(":")
        for i in map(int, idxs.split(",")):
            a = np.fromfile(root / seq / f"{i:06d}.label", dtype=np.uint32) & 0xFFFF
            b = np.fromfile(DATA / seq / "labels_rangenet" / f"{i:06d}.label", dtype=np.uint32) & 0xFFFF
            assert len(a) == len(b), (seq, i, len(a), len(b))
            r = float((a == b).mean()); c = float((_LUT[a] == _LUT[b]).mean())
            rows.append((seq, i, len(a), r, c)); tot += len(a); eq_raw += int((a == b).sum()); eq_cls += int((_LUT[a] == _LUT[b]).sum())
    print("| seq | scan | points | equal (raw ids) % | equal (20 classes) % |\n|---|---|---|---|---|")
    for s, i, n, r, c in rows: print(f"| {s} | {i} | {n} | {100*r:.3f} | {100*c:.3f} |")
    print(f"| **all** | {len(rows)} scans | {tot} | {100*eq_raw/tot:.4f} | {100*eq_cls/tot:.4f} |")
