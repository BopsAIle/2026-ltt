"""D2b — decompose the trained Lite score into its two halves, without retraining.

score_all = decoder logits (transductive ComplEx + semantic/inductive ComplEx + RotatE)
            + blend * pairwise structural logits

The blend is chosen on valid in Stage 3 (0.40 for Kegg50k). Here the SAME trained weights are
scored three ways on the case-study relations, so the gain can be attributed:
  neural : decoder only            (set_pairwise_active(False))
  struct : pairwise scorer only    (the structural channels 2,5,8,9,10)
  full   : as deployed             (decoder + blend * structural)

usage: deep_decompose.py REL [REL ...]
"""
from __future__ import annotations

import os
import sys
from collections import defaultdict

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

ROOT = "/home/anhlq/Documents/2026-ltt"
SEEDS = (42, 43, 44)
kv = C.KGView("kegg50k")


def ci(x, qn, n=5000, seed=0):
    g = defaultdict(list)
    for i, q in enumerate(qn):
        g[int(q)].append(i)
    G = [np.array(v) for v in g.values()]
    rng = np.random.default_rng(seed)
    s = np.array([x[v].sum() for v in G])
    c = np.array([len(v) for v in G])
    idx = rng.integers(0, len(G), (n, len(G)))
    return tuple(np.percentile(s[idx].sum(1) / c[idx].sum(1), [2.5, 97.5]))


for rname in sys.argv[1:]:
    tri = kv.subset("test", [rname])
    E = len(tri)
    key = f"kegg50k__test__{rname}"
    out: dict[str, list[np.ndarray]] = {"neural": [], "struct": [], "full": []}
    blends = []
    for s in SEEDS:
        ck = f"{ROOT}/prismlink_lite/runs/kegg50k/pubmedbert_s{s}_cs/best.pt"
        m, _, summ = C.load_lite(kv, ck)
        blends.append(summ["pairwise_blend"])
        ctx = m.prepare()

        def full_fn(qb, rb, side, m=m, ctx=ctx):
            with torch.no_grad():
                return m.score_all(qb, rb + m.R if side == 0 else rb, ctx)

        def struct_fn(qb, rb, side, m=m):
            with torch.no_grad():
                return m.pairwise_scorer(m.struct_engine, qb, rb + m.R if side == 0 else rb)

        for name, active in (("full", True), ("neural", False)):
            m.set_pairwise_active(active, blend=summ["pairwise_blend"] if active else 0.0)
            f = f"{C.RANKS}/{key}__dec_{name}_s{s}.npz"
            if os.path.exists(f) and np.array_equal(np.load(f)["triples"], tri):
                r = np.load(f)["ranks"]
            else:
                r = C.rank_generic(kv, tri, lambda *a: full_fn(*a), slot=True, tiebreak=False)
                np.savez_compressed(f, ranks=r, triples=tri)
            out[name].append(1.0 / r)
        f = f"{C.RANKS}/{key}__dec_struct_s{s}.npz"
        if os.path.exists(f) and np.array_equal(np.load(f)["triples"], tri):
            r = np.load(f)["ranks"]
        else:
            r = C.rank_generic(kv, tri, lambda *a: struct_fn(*a), slot=True, tiebreak=False)
            np.savez_compressed(f, ranks=r, triples=tri)
        out["struct"].append(1.0 / r)
        del m, ctx
        torch.cuda.empty_cache()

    M = {k: np.mean(v, 0) for k, v in out.items()}
    print("\n" + "#" * 92)
    print(f"# {rname}  — decomposition of the deployed score (blend = {blends[0]:.2f}), {E} test edges")
    print("#" * 92)
    for side, lab, qcol in ((1, "head -> tail", 0), (0, "tail -> head", 2)):
        sl = slice(side * E, (side + 1) * E)
        qn = tri[:, qcol]
        print(f"\n== {lab}")
        for k in ("full", "neural", "struct"):
            x = M[k][sl]
            print(f"   {k:8s} MRR {x.mean():.4f}  H@1 {np.mean(1/x <= 1):.3f}  H@10 {np.mean(1/x <= 10):.3f}")
        for a, b in (("full", "neural"), ("full", "struct")):
            d = M[a][sl] - M[b][sl]
            lo, hi = ci(d, qn)
            print(f"   {a} - {b:8s} = {d.mean():+.4f}  CI95 [{lo:+.4f},{hi:+.4f}]")
