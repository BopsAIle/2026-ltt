"""Per-gene ranking metrics shared by the FL++/baseline pass and the KLaR pass, so both are identical.

rank convention: among the candidate set only, rank = 1 + #greater + 0.5*#equal (half ties).
"""
from __future__ import annotations

import numpy as np

TOPK = 100


def gene_metrics(scores: np.ndarray, cand: np.ndarray, pos: np.ndarray, dec: np.ndarray, rng):
    """scores, cand(bool), dec(int decile of compound degree): length n_comp. pos: indices into n_comp.

    Returns (dict of scalars, top-100 candidate indices, matched-pair (win, tie, n)).
    """
    n = len(scores)
    s = np.where(cand, scores, -np.inf)
    posm = np.zeros(n, bool)
    posm[pos] = True
    npos = int((posm & cand).sum())
    if npos == 0:
        return None, None, None
    p = np.where(posm & cand)[0]
    # ranks of each positive among candidates. Two conventions, both reported:
    #  ranks        = co-positives stay in the candidate set (retrieval view; what P@k / R@k need)
    #  ranks_strict = the standard "filtered" convention, every OTHER positive removed first
    sv = s[p]
    gt = (s[None, :] > sv[:, None]).sum(1)
    eq = (s[None, :] == sv[:, None]).sum(1) - 1
    ranks = 1.0 + gt + 0.5 * eq
    co_gt = (s[p][None, :] > sv[:, None]).sum(1)
    co_eq = (s[p][None, :] == sv[:, None]).sum(1) - 1
    ranks_strict = ranks - co_gt - 0.5 * co_eq
    ncand = int(cand.sum())
    order = np.argsort(-s)[:min(TOPK, ncand)]
    hit = posm[order]
    k10, k20, k100 = min(10, ncand), min(20, ncand), min(TOPK, ncand)
    # average precision over the whole candidate set
    allo = np.argsort(-s)[:ncand]
    h = posm[allo].astype(float)
    cum = np.cumsum(h)
    prec = cum / np.arange(1, ncand + 1)
    ap = float((prec * h).sum() / npos)
    out = {
        "npos": npos, "ncand": ncand,
        "mrr_pairs": float((1.0 / ranks).sum()), "n_pairs": npos,
        "mrr_gene": float(np.mean(1.0 / ranks)),
        "mrr_pairs_strict": float((1.0 / ranks_strict).sum()),
        "mrr_gene_strict": float(np.mean(1.0 / ranks_strict)),
        "first_hit": float(ranks.min()),
        "p10": float(hit[:k10].sum() / k10),
        "p20": float(hit[:k20].sum() / k20),
        "p100": float(hit[:k100].sum() / k100),
        "r100": float(hit[:k100].sum() / npos),
        "hits10_pairs": float((ranks <= 10).sum()),
        "hits100_pairs": float((ranks <= 100).sum()),
        "ap": ap,
    }
    # degree-matched pairs: for each positive, one negative from the same compound-degree decile
    win = tie = tot = 0
    negpool = {}
    for d in np.unique(dec[p]):
        m = np.where(cand & ~posm & (dec == d))[0]
        if len(m):
            negpool[d] = m
    for i, pi in enumerate(p):
        m = negpool.get(dec[pi])
        if m is None:
            continue
        q = m[rng.integers(0, len(m))]
        tot += 1
        if s[pi] > s[q]:
            win += 1
        elif s[pi] == s[q]:
            tie += 1
    return out, order.astype(np.int16), (win, tie, tot)


def pooled(rows, field):
    """rows: list of per-gene dicts. Pair-weighted MRR / hits, as in the earlier reports."""
    npairs = sum(r["n_pairs"] for r in rows)
    if field == "mrr_pairs":
        return sum(r["mrr_pairs"] for r in rows) / max(npairs, 1)
    if field == "hits10_pairs":
        return sum(r["hits10_pairs"] for r in rows) / max(npairs, 1)
    if field == "hits100_pairs":
        return sum(r["hits100_pairs"] for r in rows) / max(npairs, 1)
    return float(np.mean([r[field] for r in rows]))
