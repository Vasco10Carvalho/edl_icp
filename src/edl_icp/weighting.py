"""Per-point multipliers m_i applied on top of the KISS-ICP Geman-McClure weight.

All weight functions share the interface   wf(pre, source, cls_src, tree) -> (len(source),) float64
  pre: full preprocessed scan (N,3), source: ICP points (M,3), cls_src: predicted class per source point,
  tree: cKDTree(pre). None of them looks at ground truth.
"""
import numpy as np
from .features import point_features
from .sampling import RANGE_EDGES

CURV_EDGES = np.array([0.002, 0.005, 0.01, 0.02, 0.05, 0.1])      # scan-side curvature bins (table T)

# lambda_class tables read (read-only) from the .geom shaders; mapped to the 20 training ids
# (0 unlabeled, 1 car, 2 bicycle, 3 motorcycle, 4 truck, 5 other-vehicle, 6 person, 7 bicyclist, 8 motorcyclist,
#  9 road, 10 parking, 11 sidewalk, 12 other-ground, 13 building, 14 fence, 15 vegetation, 16 trunk, 17 terrain,
#  18 pole, 19 traffic-sign). Classes absent from the shader branches keep the shader default 1.0.
LAMBDA_V1 = {0: 1.0, 1: .1, 2: 1.0, 3: 0., 4: .1, 5: .1, 6: 0., 7: 0., 8: 0., 9: 1., 10: .9, 11: .9, 12: .7,
             13: 1., 14: .9, 15: .4, 16: .8, 17: .7, 18: .8, 19: .8}
LAMBDA_V2 = {0: 1.0, 1: .2, 2: .3, 3: 0., 4: .2, 5: .2, 6: 0., 7: 0., 8: 0., 9: 1., 10: 1., 11: 1., 12: .8,
             13: 1., 14: .9, 15: .6, 16: .9, 17: .8, 18: .9, 19: .9}


def m_alea_from_R(R, R_ref, lo=0.25, hi=1.75, eps=1e-6):
    return np.clip(R_ref / (R + eps), lo, hi)


class LambdaWeights:
    """Control L: m_i = lambda_class[class_i] (manual per-class weights; no GT, no learning)."""
    needs_features = False

    def __init__(self, table):
        self.lut = np.array([table[c] for c in range(20)], dtype=np.float64)

    def __call__(self, pre, source, cls_src, tree):
        return self.lut[cls_src]


def table_key(feat, cls):
    rb = np.clip(np.searchsorted(RANGE_EDGES, feat[:, 0], side="right") - 1, 0, 4)
    cb = np.digitize(feat[:, 2], CURV_EDGES)
    return (cls.astype(np.int64) * 5 + rb) * 8 + cb, cls.astype(np.int64) * 5 + rb


def fit_table(feat, cls, y, min_count=20):
    """Class x range x curvature lookup of P(bin | cell) with class x range and global back-off (+1 smoothing)."""
    kf, kc = table_key(feat, cls)
    nf, nc = 20 * 5 * 8, 20 * 5
    cf = np.zeros((nf, 5)); np.add.at(cf, (kf, y), 1)
    cc = np.zeros((nc, 5)); np.add.at(cc, (kc, y), 1)
    glob = np.bincount(y, minlength=5).astype(float)
    P_c = np.where(cc.sum(1, keepdims=True) >= min_count, (cc + 1) / (cc + 1).sum(1, keepdims=True), (glob + 1) / (glob + 1).sum())
    P_f = np.where(cf.sum(1, keepdims=True) >= min_count, (cf + 1) / (cf + 1).sum(1, keepdims=True), P_c[np.arange(nf) // 8])
    return P_f


class TableWeights:
    """Control T: table (class x range x curvature) -> p_bar -> R -> m_alea; c_epi = 1 (so m_evidential = m_alea)."""
    needs_features = True

    def __init__(self, P, ck, R_ref, lo=0.25, hi=1.75, feat_k=20, feat_radius=0.5):
        self.P, self.ck, self.R_ref, self.lo, self.hi = P, np.asarray(ck), R_ref, lo, hi
        self.R_cell = P @ (self.ck ** 2)
        self.k, self.r = feat_k, feat_radius

    def __call__(self, pre, source, cls_src, tree):
        feat = point_features(pre, source, tree, k=self.k, radius=self.r)
        kf, _ = table_key(feat, cls_src)
        return m_alea_from_R(self.R_cell[kf], self.R_ref, self.lo, self.hi)
