"""Bootstrap helpers shared by s6_analyze.py (report tables) and s7_strata.py (strata tables).

One module, so both scripts resample genes the SAME way: a single resample matrix per
(n, n_boot, seed) is reused for every comparison, which is what makes the paired deltas
comparable across baselines. cs4_common.paired_bootstrap draws fresh indices per call and is
NOT interchangeable with these.
"""
from __future__ import annotations

import numpy as np

_IDX: dict = {}


def idx(n, nb=2000, seed=0):
    if (n, nb, seed) not in _IDX:
        rng = np.random.default_rng(seed)
        _IDX[(n, nb, seed)] = rng.integers(0, n, (nb, n))
    return _IDX[(n, nb, seed)]


def boot(v, n=2000, seed=0):
    """mean and 95% percentile interval of the mean, resampling the entries (= genes)."""
    v = np.asarray(v, float)
    if len(v) == 0:
        return float("nan"), float("nan"), float("nan")
    bs = v[idx(len(v), n, seed)].mean(1)
    return v.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def paired(a, b, n=2000, seed=0):
    """mean(a) - mean(b) and its 95% interval, resampling genes jointly (paired)."""
    d = np.asarray(a, float) - np.asarray(b, float)
    if len(d) == 0:
        return float("nan"), float("nan"), float("nan")
    bs = d[idx(len(d), n, seed)].mean(1)
    return d.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def pair_mrr(Z, key, m, mask=None, strict=False):
    """pair-weighted MRR, the convention of the earlier reports. mask selects genes."""
    f = "mrr_pairs_strict" if strict else "mrr_pairs"
    s = Z[f"{key}__{m}__{f}"]
    n = Z[f"{key}__{m}__n_pairs"]
    if mask is not None:
        s, n = s[mask], n[mask]
    return s.sum() / max(n.sum(), 1)
