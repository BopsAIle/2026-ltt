"""Exploration pass: PrismLink-Lite vs cheap baselines on practical relation subsets.

Runs on the VALID split only (the TEST split is reserved for the pre-registered confirmation),
caches every rank vector, and prints MRR per method x slice so a favourable, *practically
meaningful* slice can be identified.

usage: explore.py DATASET CKPT SPLIT REL[,REL...]   [--batch N] [--max E]
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

ds, ckpt, split, rels = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4].split(",")
batch = int(next((a.split("=")[1] for a in sys.argv[5:] if a.startswith("--batch=")), 256))
maxE = int(next((a.split("=")[1] for a in sys.argv[5:] if a.startswith("--max=")), 0))
tag = next((a.split("=")[1] for a in sys.argv[5:] if a.startswith("--tag=")), "")

t0 = time.time()
kv = C.KGView(ds)
tri = kv.subset(split, rels)
if maxE and len(tri) > maxE:
    tri = tri[np.random.RandomState(42).choice(len(tri), maxE, replace=False)]
E = len(tri)
key = f"{ds}__{split}__{'+'.join(rels)}{tag}".replace("/", "_").replace(" ", "_")
print(f"[{ds}] {split} | rels={rels} | E={E} | N={kv.N} | {time.time()-t0:.0f}s", flush=True)
if E == 0:
    sys.exit("empty subset")

md_f = f"{C.RANKS}/{key}__meta.npz"
if os.path.exists(md_f):
    md = dict(np.load(md_f))
else:
    md = C.meta(kv, tri)
    np.savez_compressed(md_f, triples=tri, **md)
    print(f"  meta done {time.time()-t0:.0f}s", flush=True)

RK: dict[str, np.ndarray] = {}


def get(name: str, fn, slot: bool, tiebreak: bool):
    f = f"{C.RANKS}/{key}__{name}.npz"
    if os.path.exists(f):
        d = np.load(f)
        if np.array_equal(d["triples"], tri):
            RK[name] = d["ranks"]
            print(f"  [cache] {name}", flush=True)
            return
    t = time.time()
    r = C.rank_generic(kv, tri, fn(), slot, tiebreak, batch=batch)
    np.savez_compressed(f, ranks=r, triples=tri)
    RK[name] = r
    print(f"  [calc ] {name:10s} MRR={C.mrr(r):.4f}  ({time.time()-t:.0f}s)", flush=True)


# --- PrismLink-Lite: untyped (paper protocol) and slot-constrained (what baselines get)
_model = {}


def lite_fn():
    if "m" not in _model:
        _model["m"], _, _ = C.load_lite(kv, ckpt)
    return C.make_lite(_model["m"])


get("lite", lite_fn, slot=False, tiebreak=False)
get("lite_slot", lite_fn, slot=True, tiebreak=False)
for b in C.BASELINES:
    get(b, (lambda bb=b: (lambda: C.make_baseline(kv, bb)))(), slot=True, tiebreak=(b != "pop"))

# ----------------------------------------------------------------- slices
q_unseen = md["q_deg"] == 0
a_unseen = md["a_deg"] == 0
SL = {
    "all": np.ones(2 * E, bool),
    "side0_head_pred": md["side"] == 0,
    "side1_tail_pred": md["side"] == 1,
    "a_deg<=2": md["a_deg"] <= 2,
    "a_deg_3_10": (md["a_deg"] >= 3) & (md["a_deg"] <= 10),
    "a_deg>10": md["a_deg"] > 10,
    "q_unseen(c2q)": q_unseen & ~a_unseen,
    "a_unseen(c2a)": a_unseen & ~q_unseen,
    "both_unseen(c3)": q_unseen & a_unseen,
    "no_direct_edge": ~md["direct"],
    "no_2hop_path": ~md["hop2"],
    "has_2hop_path": md["hop2"],
    "no2hop & a_deg>10": (~md["hop2"]) & (md["a_deg"] > 10),
    "no2hop & side1": (~md["hop2"]) & (md["side"] == 1),
    "no2hop & side0": (~md["hop2"]) & (md["side"] == 0),
}
if len(rels) > 1:
    for r in rels:
        SL[f"rel={r}"] = md["r"] == kv.rel2id[r]

names = ["lite", "lite_slot"] + list(C.BASELINES)
print("\n" + "=" * 118)
print(f"{'slice':<22}{'n':>7}  " + "".join(f"{n:>11}" for n in names))
print("=" * 118)
rows = []
for sname, m in SL.items():
    n = int(m.sum())
    if n < 30:
        continue
    vals = {nm: C.mrr(RK[nm][m]) for nm in names}
    best_base = max((vals[b] for b in C.BASELINES))
    win = vals["lite_slot"] - best_base
    rows.append((sname, n, vals, win))
    line = f"{sname:<22}{n:>7}  " + "".join(f"{vals[nm]:>11.4f}" for nm in names)
    print(line + ("   <<< LITE WINS" if win > 0 else ""))
print("=" * 118)
print("\nLite_slot minus best baseline, with paired bootstrap 95% CI:")
for sname, n, vals, win in sorted(rows, key=lambda x: -x[3]):
    m = SL[sname]
    bb = max(C.BASELINES, key=lambda b: vals[b])
    d = 1.0 / RK["lite_slot"][m] - 1.0 / RK[bb][m]
    lo, hi = C.boot_ci(d)
    flag = "PASS" if lo > 0 else ("~" if win > 0 else "fail")
    print(f"  {sname:<22} n={n:>6}  vs {bb:<8} {win:+.4f} [{lo:+.4f},{hi:+.4f}]  {flag}")
print(f"\ntotal {time.time()-t0:.0f}s")
