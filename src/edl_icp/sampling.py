"""Stratified sampling by (predicted class x range bin). The ICP `source` set has only ~2k points/frame,
so stratification is applied over the whole training set by capping every cell."""
import numpy as np

RANGE_EDGES = np.array([0, 10, 20, 30, 50, 1e9])


def cells(cls, rng):
    rb = np.clip(np.searchsorted(RANGE_EDGES, rng, side="right") - 1, 0, len(RANGE_EDGES) - 2)
    return cls.astype(np.int64) * (len(RANGE_EDGES) - 1) + rb


def stratified_mask(cls, rng, cap, seed=0):
    """Boolean mask keeping at most `cap` points per cell (uniformly at random, fixed seed)."""
    rs = np.random.RandomState(seed)
    c = cells(cls, rng)
    order = rs.permutation(len(c))
    keep = np.zeros(len(c), bool)
    seen = {}
    for i in order:
        n = seen.get(c[i], 0)
        if n < cap:
            keep[i] = True; seen[c[i]] = n + 1
    return keep
