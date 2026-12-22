"""Robustness + qualitative examples for case studies #9 and #10.

1. Per-seed check: does the WORST of the three Lite seeds still beat the best baseline?
   (A mean-over-seeds win can hide one lucky seed.)
2. Concrete cases: test queries where Lite puts the true answer first and the best
   baseline does not, with human-readable entity names.
3. Top-ranked NOVEL predictions (not an edge in train/valid/test) for a few well-known
   query entities, i.e. what the model would actually hand a lab.

usage: robust_examples.py REL   (DRUG_TARGET_GENE | DISEASE_GENE)
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

rel = sys.argv[1]
SEEDS = (42, 43, 44)
kv = C.KGView("kegg50k")
tri = kv.subset("test", [rel])
E = len(tri)
key = f"kegg50k__test__{rel}"

RK = {}
for s in SEEDS:
    RK[f"lite_s{s}"] = np.load(f"{C.RANKS}/{key}__lite_s{s}.npz")["ranks"]
for b in C.BASELINES:
    RK[b] = np.load(f"{C.RANKS}/{key}__{b}.npz")["ranks"]

print(f"########## {rel}  (test, E={E})\n")
print("1) PER-SEED ROBUSTNESS")
for side, lab in ((1, "head->tail"), (0, "tail->head")):
    sl = slice(side * E, (side + 1) * E)
    best = max(C.BASELINES, key=lambda b: (1 / RK[b][sl]).mean())
    bm = (1 / RK[best][sl]).mean()
    per = {s: (1 / RK[f'lite_s{s}'][sl]).mean() for s in SEEDS}
    worst = min(per.values())
    print(f"   {lab}: best baseline = {best} {bm:.4f} | Lite per seed "
          + " ".join(f"s{s}={v:.4f}" for s, v in per.items())
          + f" | worst seed {worst:+.4f} vs baseline = {worst - bm:+.4f} "
          + ("OK (every seed wins)" if worst > bm else "NOT every seed wins"))

# ------------------------------------------------------------------ names
NAMES = json.load(open(f"{kv.data_dir}/fp_names_rich.json"))
I2E = [str(kv.kg.kg.index2entity[i]) for i in range(kv.N)]


def nm(i):
    e = I2E[i]
    return f"{NAMES.get(e, {}).get('name', e)[:46]} [{e}]"


print("\n2) CASES WHERE LITE IS RIGHT FIRST AND THE BEST BASELINE IS NOT")
for side, lab, qcol, acol in ((1, "drug/disease -> gene", 0, 2), (0, "gene -> drug/disease", 2, 0)):
    sl = slice(side * E, (side + 1) * E)
    best = max(C.BASELINES, key=lambda b: (1 / RK[b][sl]).mean())
    lite = np.mean([RK[f"lite_s{s}"][sl] for s in SEEDS], 0)
    bl = RK[best][sl]
    sel = np.where((lite <= 1.0) & (bl >= 5))[0]
    order = sel[np.argsort(-bl[sel])][:6]
    print(f"\n   [{lab}]  (best baseline = {best})")
    for i in order:
        print(f"     {nm(tri[i, qcol])}\n       -> {nm(tri[i, acol])}"
              f"   Lite rank {lite[i]:.0f} | {best} rank {bl[i]:.0f}")

# ------------------------------------------------------------------ novel predictions
print("\n3) TOP NOVEL PREDICTIONS (edge absent from train+valid+test)")
ck = f"/home/anhlq/Documents/2026-ltt/prismlink_lite/runs/kegg50k/pubmedbert_s42_cs/best.pt"
model, _, _ = C.load_lite(kv, ck)
ctx = model.prepare()
r_id = kv.rel2id[rel]
# query entities = the busiest heads of this relation in train (well-studied drugs/diseases)
heads, cnts = np.unique(kv.train[kv.train[:, 1] == r_id, 0], return_counts=True)
picks = heads[np.argsort(-cnts)][:5]
cand_ok = torch.as_tensor(kv.cnt[1][r_id] > 0, device=C.DEV)
with torch.no_grad():
    for q in picks:
        qt = torch.as_tensor([q], device=C.DEV)
        rt = torch.as_tensor([r_id], device=C.DEV)
        s = model.score_all(qt, rt, ctx).double()[0]
        s[~cand_ok] = -float("inf")
        for t in kv.known_t.get((int(q), r_id), ()):
            s[t] = -float("inf")
        top = torch.topk(s, 5).indices.cpu().numpy()
        print(f"\n   {nm(int(q))}  ({int(cnts[list(heads).index(q)])} known {rel} edges in train)")
        for j, t in enumerate(top, 1):
            print(f"     {j}. {nm(int(t))}")
