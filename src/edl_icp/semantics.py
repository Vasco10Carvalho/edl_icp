"""Predicted semantic labels (RangeNet++ / SalsaNext). GT labels (`labels/`) must never be used here."""
from pathlib import Path
import numpy as np

# SemanticKITTI raw id -> 20-class training id (0 = unlabeled/outlier), from semantic-kitti.yaml
_LEARNING_MAP = {0: 0, 1: 0, 10: 1, 11: 2, 13: 5, 15: 3, 16: 5, 18: 4, 20: 5, 30: 6, 31: 7, 32: 8,
                 40: 9, 44: 10, 48: 11, 49: 12, 50: 13, 51: 14, 52: 0, 60: 9, 70: 15, 71: 16,
                 72: 17, 80: 18, 81: 19, 99: 0, 252: 1, 253: 7, 254: 6, 255: 8, 256: 5, 257: 5,
                 258: 4, 259: 5}
NUM_CLASSES = 20
CLASS_NAMES = ["unlabeled", "car", "bicycle", "motorcycle", "truck", "other-vehicle", "person",
               "bicyclist", "motorcyclist", "road", "parking", "sidewalk", "other-ground",
               "building", "fence", "vegetation", "trunk", "terrain", "pole", "traffic-sign"]
_LUT = np.zeros(65536, dtype=np.uint8)
for k, v in _LEARNING_MAP.items():
    _LUT[k] = v

PRED_DIRS = {"rangenet": "labels_rangenet", "salsanext": "labels_salsanext"}


def load_predicted_classes(data_dir, sequence, idx, source="rangenet"):
    """Return the predicted 20-class training ids for scan `idx` (uint8, one per raw point)."""
    p = Path(data_dir) / "sequences" / sequence / PRED_DIRS[source] / f"{idx:06d}.label"
    raw = np.fromfile(p, dtype=np.uint32)
    return _LUT[(raw & 0xFFFF).astype(np.uint16)]
