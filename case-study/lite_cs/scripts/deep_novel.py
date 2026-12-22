"""D4 — precision of NOVEL proposals, checked against what KEGG lists TODAY.

The held-out evaluation of CS#9/#10 asks "where does the model rank an edge we hid from it".
A lab asks the opposite question: "of the brand-new links the model proposes, how many are real?"

For every query entity that has at least one edge of the relation in train:
  * rank the slot-constrained candidate pool,
  * drop every candidate that is already an edge in Kegg50k (train+valid+test)
    -> what is left are proposals the model is making for the first time,
  * take the top k, and check them against `case-study/kegg50k/data/new_edge_sets.json`,
    i.e. the edges KEGG curates today but Kegg50k does not contain.

Two ground truths:
  KEGG-today  = every category (strict_post2020 + added_2018_2020 + present_2017_omitted
                + truncation_fix) -- the link exists in KEGG now,
  post-2020   = strict_post2020 only -- the link was added after the snapshot, so it could not
                have been known.

Because KEGG only lists curated links, precision here is a LOWER BOUND: a proposal counted as
wrong may simply not be curated yet.

usage: deep_novel.py REL [--k=10] [--models=lite,ppr,pprrw,nncopy,aa,pc,pop,ComplEx,DistMult,RGCN]
"""
from __future__ import annotations

import json
import os
import sys
from collections import defaultdict

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

ROOT = "/home/anhlq/Documents/2026-ltt"
rname = sys.argv[1]
opt = {a.split("=")[0]: a.split("=")[1] for a in sys.argv[2:] if "=" in a}
KS = [int(x) for x in opt.get("--k", "1,5,10,20").split(",")]
WANT = opt.get("--models", "lite,ComplEx,DistMult,RGCN,ppr,pprrw,nncopy,aa,pop").split(",")

kv = C.KGView("kegg50k")
rid = kv.rel2id[rname]
E2I = kv.kg.kg.entity2index
NAMES = json.load(open(f"{kv.data_dir}/fp_names_rich.json"))
I2E = [str(kv.kg.kg.index2entity[i]) for i in range(kv.N)]

NES = json.load(open(f"{ROOT}/case-study/kegg50k/data/new_edge_sets.json"))[rname]
today, post2020 = defaultdict(set), defaultdict(set)
for cat, lst in NES.items():
    for x in lst:
        if x[0] in E2I and x[1] in E2I:
            h, t = E2I[x[0]], E2I[x[1]]
            today[h].add(t)
            if cat == "strict_post2020":
                post2020[h].add(t)

# queries = heads of this relation in train; candidate pool = tail-slot fillers in train
heads = np.unique(kv.train[kv.train[:, 1] == rid, 0])
pool = np.where(kv.cnt[1][rid] > 0)[0]
pool_t = torch.as_tensor(pool, device=C.DEV)
known_all = defaultdict(set)
for h, r, t in np.asarray(kv.kg.total_data, dtype=np.int64).tolist():
    if r == rid:
        known_all[h].add(t)

print(f"[{rname}] query heads in train = {len(heads)} | candidate pool = {len(pool)} | "
      f"KEGG-today extra edges = {sum(len(v) for v in today.values())} "
      f"(post-2020 {sum(len(v) for v in post2020.values())})\n", flush=True)

# ---------------------------------------------------------------- scorers
SC: dict[str, object] = {}
if "lite" in WANT:
    m, _, _ = C.load_lite(kv, f"{ROOT}/prismlink_lite/runs/kegg50k/pubmedbert_s42_cs/best.pt")
    ctx = m.prepare()

    def _lite(q):
        with torch.no_grad():
            return m.score_all(torch.as_tensor([q], device=C.DEV),
                               torch.as_tensor([rid], device=C.DEV), ctx).double()[0]
    SC["lite"] = _lite

for mdl in ("ComplEx", "DistMult", "RGCN"):
    ck = f"{ROOT}/case-study/lite_cs/kge_ckpt/{mdl}_s42.pt"
    if mdl in WANT and os.path.exists(ck):
        sys.path.insert(0, ROOT)
        from baselines_kge.kge_models import MODELS

        d = torch.load(ck, map_location="cpu", weights_only=False)
        a = d["args"]
        extra = {}
        if mdl == "RGCN":
            extra["train_triples"] = torch.as_tensor(kv.train, dtype=torch.long)
        net = MODELS[mdl](kv.N, kv.R * 2, a["dim"], **extra).to(C.DEV)
        net.load_state_dict(d["state_dict"])
        net.eval()
        kctx = net.prepare()

        def _kge(q, net=net, kctx=kctx):
            with torch.no_grad():
                return net.score_all(torch.as_tensor([q], device=C.DEV),
                                     torch.as_tensor([rid], device=C.DEV), kctx).double()[0]
        SC[mdl] = _kge

for b in ("ppr", "pprrw", "nncopy", "aa", "pc", "pop"):
    if b in WANT:
        fn = C.make_baseline(kv, b)
        SC[b] = (lambda q, fn=fn: fn(torch.as_tensor([q], device=C.DEV),
                                     torch.as_tensor([rid], device=C.DEV), 1).double()[0])

print("scorers:", list(SC), "\n", flush=True)

# ---------------------------------------------------------------- evaluate
res = {k: {kk: [] for kk in KS} for k in SC}
res2 = {k: {kk: [] for kk in KS} for k in SC}
rand = {kk: [] for kk in KS}
hits_log: dict[str, list] = {k: [] for k in SC}

for q in heads:
    q = int(q)
    seen = known_all[q]
    novel = np.array([c for c in pool if c not in seen], dtype=np.int64)
    if len(novel) < max(KS):
        continue
    gt, gt2 = today.get(q, set()), post2020.get(q, set())
    nt = len([c for c in novel if c in gt])
    for kk in KS:
        rand[kk].append(nt / len(novel))
    for name, fn in SC.items():
        s = fn(q).cpu().numpy()
        order = novel[np.argsort(-s[novel], kind="stable")]
        for kk in KS:
            top = order[:kk]
            res[name][kk].append(np.mean([c in gt for c in top]))
            res2[name][kk].append(np.mean([c in gt2 for c in top]))
        for c in order[:10]:
            if c in gt:
                hits_log[name].append((q, int(c), c in gt2))

print("=" * 104)
print(f"PRECISION@k OF NOVEL PROPOSALS — {rname}  "
      f"(averaged over {len(rand[KS[0]])} query entities)")
print("=" * 104)
hdr = f"{'model':<12}" + "".join(f"{'P@'+str(k):>12}" for k in KS) + "   | post-2020 only"
print(hdr)
order_models = sorted(SC, key=lambda n: -np.mean(res[n][max(KS)]))
for name in order_models:
    line = f"{name:<12}" + "".join(f"{np.mean(res[name][k]):>12.4f}" for k in KS)
    line += "   | " + " ".join(f"P@{k}={np.mean(res2[name][k]):.4f}" for k in KS)
    print(line)
print(f"{'random':<12}" + "".join(f"{np.mean(rand[k]):>12.4f}" for k in KS))

# paired bootstrap over query entities: lite minus each rival, on each k
print("\npaired bootstrap 95% CI over query entities (lite - rival), KEGG-today ground truth:")
rng = np.random.default_rng(0)
nq = len(rand[KS[0]])
boot_idx = rng.integers(0, nq, (5000, nq))
for name in order_models:
    if name == "lite":
        continue
    parts = []
    for k in KS:
        d = np.asarray(res["lite"][k]) - np.asarray(res[name][k])
        lo, hi = np.percentile(d[boot_idx].mean(1), [2.5, 97.5])
        sig = "PASS" if lo > 0 else ("fail" if hi < 0 else "ns")
        parts.append(f"P@{k} {d.mean():+.4f}[{lo:+.4f},{hi:+.4f}]{sig}")
    print(f"   vs {name:<10} " + "  ".join(parts))
print()
for name in order_models:
    k = max(KS)
    lift = np.mean(res[name][k]) / max(np.mean(rand[k]), 1e-12)
    print(f"   {name:<12} top-{k}: {len(hits_log[name])} proposals confirmed by KEGG today, "
          f"lift over random = {lift:.1f}x")

# a few concrete confirmed proposals from the leader
lead = order_models[0]


def nm(i):
    e = I2E[i]
    return f"{NAMES.get(e, {}).get('name', e)[:40]} [{e}]"


print(f"\nconfirmed novel proposals of '{lead}' (first 12, * = added to KEGG after 2020):")
for q, c, newish in hits_log[lead][:12]:
    print(f"   {'*' if newish else ' '} {nm(q)}  ->  {nm(c)}")
