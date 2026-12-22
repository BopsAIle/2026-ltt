"""Pre-registered confirmation runs for case studies #9 and #10 (see ../PREREG.md).

Evaluates PrismLink-Lite (3 seeds, mean reciprocal rank) against 7 non-learned baselines on a
relation subset of a held-out split, under the identical slot-constrained filtered protocol.
Reports MRR / H@1 / H@3 / H@10, Lite minus every rival with a bootstrap 95% CI resampled over
QUERY ENTITIES, and the screening-budget view (hit-rate@k, fold-enrichment over random,
number of assays needed to recover 50% / 80% of the true links).

usage: confirm.py DATASET SPLIT REL[,REL...] [--seeds=42,43,44] [--batch=256] [--tag=X]
"""
from __future__ import annotations

import os
import sys
import time
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

ds, split, rels = sys.argv[1], sys.argv[2], sys.argv[3].split(",")
opt = {a.split("=")[0]: a.split("=")[1] for a in sys.argv[4:] if "=" in a}
seeds = [int(s) for s in opt.get("--seeds", "42,43,44").split(",")]
batch = int(opt.get("--batch", 256))
tag = opt.get("--tag", "")

kv = C.KGView(ds)
tri = kv.subset(split, rels)
E = len(tri)
key = f"{ds}__{split}__{'+'.join(rels)}{tag}".replace("/", "_").replace(" ", "_")
print(f"[CONFIRM] {ds} {split} rels={rels} E={E} seeds={seeds}\n", flush=True)

RK: dict[str, np.ndarray] = {}


def get(name, fn, slot=True, tiebreak=True):
    f = f"{C.RANKS}/{key}__{name}.npz"
    if os.path.exists(f):
        d = np.load(f)
        if np.array_equal(d["triples"], tri):
            RK[name] = d["ranks"]
            return
    t = time.time()
    r = C.rank_generic(kv, tri, fn(), slot, tiebreak, batch=batch)
    np.savez_compressed(f, ranks=r, triples=tri)
    RK[name] = r
    print(f"  [calc] {name:10s} ({time.time()-t:.0f}s)", flush=True)


for s in seeds:
    ck = f"/home/anhlq/Documents/2026-ltt/prismlink_lite/runs/{ds}/pubmedbert_s{s}_cs/best.pt"
    holder: dict = {}

    def mk(ck=ck, holder=holder):
        if "m" not in holder:
            holder["m"], _, _ = C.load_lite(kv, ck)
        return C.make_lite(holder["m"])
    # Lite gets the same slot constraint as the baselines, and no popularity tie-break.
    get(f"lite_s{s}", mk, slot=True, tiebreak=False)
    holder.clear()
    import torch
    torch.cuda.empty_cache()

for b in C.BASELINES:
    get(b, (lambda bb=b: (lambda: C.make_baseline(kv, bb)))(), slot=True, tiebreak=(b != "pop"))

RR = {"lite": np.mean([1.0 / RK[f"lite_s{s}"] for s in seeds], 0)}
for b in C.BASELINES:
    RR[b] = 1.0 / RK[b]
rivals = list(C.BASELINES)


def ci_by_entity(x, qn, n=5000, seed=0):
    g = defaultdict(list)
    for i, q in enumerate(qn):
        g[int(q)].append(i)
    G = [np.array(v) for v in g.values()]
    rng = np.random.default_rng(seed)
    s = np.array([x[v].sum() for v in G])
    c = np.array([len(v) for v in G])
    idx = rng.integers(0, len(G), (n, len(G)))
    return tuple(np.percentile(s[idx].sum(1) / c[idx].sum(1), [2.5, 97.5]))


# candidate pool size per direction (= assay panel a lab would have to screen)
pool = {}
for side in (0, 1):
    ids = [kv.rel2id[r] if not isinstance(r, int) else r for r in rels]
    pool[side] = int(np.mean([(kv.cnt[side][i] > 0).sum() for i in ids]))

for side, lab in ((1, "head -> tail"), (0, "tail -> head")):
    sl = slice(side * E, (side + 1) * E)
    qn = tri[:, 0] if side == 1 else tri[:, 2]
    print("=" * 100)
    print(f"== {key}  [{lab}]  n_edges={E}  n_query_entities={len(set(qn.tolist()))}  "
          f"candidate_pool={pool[side]}")
    print("=" * 100)
    order = sorted(RR, key=lambda f: -RR[f][sl].mean())
    for f in order:
        x = RR[f][sl]
        print(f"   {f:9s} MRR {x.mean():.4f}  H@1 {np.mean(1/x <= 1):.3f}  "
              f"H@3 {np.mean(1/x <= 3):.3f}  H@10 {np.mean(1/x <= 10):.3f}"
              + ("  *LITE*" if f == "lite" else ""))
    best = max(rivals, key=lambda f: RR[f][sl].mean())
    print(f"\n   best non-learned baseline = {best}")
    for f in rivals:
        d = RR["lite"][sl] - RR[f][sl]
        lo, hi = ci_by_entity(d, qn)
        sig = "PASS" if lo > 0 else ("fail" if hi < 0 else "ns  ")
        print(f"   lite - {f:8s} = {d.mean():+.4f}  CI95 [{lo:+.4f},{hi:+.4f}]  "
              f"W/L {int((d>0).sum())}/{int((d<0).sum())}  {sig}"
              + ("   <= BEST RIVAL" if f == best else ""))

    # ---- screening-budget view
    print(f"\n   screening budget (pool = {pool[side]} candidates, random hit-rate = k/pool):")
    print(f"   {'k':>5}  " + "".join(f"{m:>18}" for m in ("lite", best, "random")))
    for k in (1, 5, 10, 20, 50):
        row = f"   {k:>5}  "
        for m in ("lite", best):
            h = float(np.mean(1.0 / RR[m][sl] <= k))
            row += f"{h:>8.3f} ({h/(k/pool[side]):>5.1f}x)"
        row += f"{k/pool[side]:>18.4f}"
        print(row)
    for frac in (0.5, 0.8):
        need = {}
        for m in ("lite", best):
            rk = np.sort(1.0 / RR[m][sl])
            i = int(np.ceil(frac * len(rk))) - 1
            need[m] = rk[i]
        print(f"   assays needed to recover {int(frac*100)}% of true links: "
              f"lite {need['lite']:.0f}  vs  {best} {need[best]:.0f}  "
              f"(saving {need[best]-need['lite']:+.0f})")
    print()
