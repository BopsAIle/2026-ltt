"""Step 8: readable examples, picked by a rule fixed before looking.

Every rank here is read off the stored top-100 lists (s4/s5 saved the 100 best candidate columns per
gene per model), so positions <= 100 are exact and anything absent is reported as >100. No re-scoring.

Rule A (does FL++ ever find something no baseline finds?): a gene where a true answer sits in FL++'s
top 10 for ALL THREE seeds, and no other model has ANY true answer in its top 30.
Rule B (the mirror, what FL++ misses): mp_coperturb has a true answer in its top 3 while no FL++ seed
has one in its top 50.

usage: s8_examples.py [REL ...]   -> out/examples.tsv (+ stdout summary)
"""
from __future__ import annotations

import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cs4_common import OUT_DIR, RELS, SEEDS, get_kg, load_scored

RELS_RUN = sys.argv[1:] or list(RELS)
TAG = os.environ.get("CS4_TAG", "")
FLS = [f"flpp_s{s}" for s in SEEDS]
kg = get_kg()
rows = []


def best_pos(T, g_i, pset):
    """1-based position of the best true answer inside this model's top-100 list, or 101."""
    lst = T[g_i]
    for j, c in enumerate(lst.tolist()):
        if c >= 0 and c in pset:
            return j + 1
    return 101


for REL in RELS_RUN:
    Z, models = load_scored(REL, TAG)
    r = kg.rid(REL)
    comp = kg.compound_idx()
    cpos = {int(c): j for j, c in enumerate(comp)}
    KEYS = np.load(f"{OUT_DIR}/keys{TAG}.npz")
    rdeg = np.zeros(kg.N)
    np.add.at(rdeg, kg.train[kg.train[:, 1] == r, 2], 1)
    others = [m for m in models if m not in FLS and m != "crank_fl"]

    for key in ("A", "B"):
        pos_of = defaultdict(set)
        for g, c in zip(KEYS[f"{REL}_{key}_g"].tolist(), KEYS[f"{REL}_{key}_c"].tolist()):
            pos_of[g].add(cpos[c])
        genes = Z[f"{key}__{FLS[0]}__gene"]
        P = {m: Z[f"{key}__{m}__top100"] for m in models if f"{key}__{m}__top100" in Z}
        for i, g in enumerate(genes.tolist()):
            ps = pos_of[g]
            fl = [best_pos(P[m], i, ps) for m in FLS]
            ot = {m: best_pos(P[m], i, ps) for m in others}
            win = max(fl) <= 10 and min(ot.values()) > 30
            lose = ot.get("mp_coperturb", 101) <= 3 and min(fl) > 50
            if not (win or lose):
                continue
            # which compound was found, and by whom
            src = FLS[0] if win else "mp_coperturb"
            lst = P[src][i].tolist()
            cj = next(c for c in lst if c >= 0 and c in ps)
            rows.append({
                "rule": "A_flpp_only" if win else "B_metapath_only", "rel": REL, "key": key,
                "gene": kg.name_of[g], "gene_entrez": kg.entrez(g), "gene_rdeg": int(rdeg[g]),
                "compound": kg.name_of[int(comp[cj])], "compound_db": kg.drugbank_id(int(comp[cj])),
                "n_answers": len(ps),
                **{f"rank_{m}": v for m, v in zip(FLS, fl)},
                **{f"rank_{m}": v for m, v in ot.items()},
            })

# ---- symmetric version of rule A: how often is EACH model the only one to find an answer? ----
# "unique find" = this model has a true answer in its top 10 while every other model (the two other
# FL++ seeds excluded, since they are the same model) has none in its top 30.
print("\n## Unique finds per model (own top-10, every other model's top-30 empty)")
print("| model | key A | key B |")
print("|---|---|---|")
uniq = {}
for REL in RELS_RUN:
    Z, models = load_scored(REL, TAG)
    r = kg.rid(REL)
    comp = kg.compound_idx()
    cpos = {int(c): j for j, c in enumerate(comp)}
    KEYS = np.load(f"{OUT_DIR}/keys{TAG}.npz")
    for key in ("A", "B"):
        pos_of = defaultdict(set)
        for g, c in zip(KEYS[f"{REL}_{key}_g"].tolist(), KEYS[f"{REL}_{key}_c"].tolist()):
            pos_of[g].add(cpos[c])
        genes = Z[f"{key}__{FLS[0]}__gene"]
        P = {m: Z[f"{key}__{m}__top100"] for m in models if f"{key}__{m}__top100" in Z}
        BP = {m: np.array([best_pos(P[m], i, pos_of[g]) for i, g in enumerate(genes.tolist())])
              for m in P}
        for m in P:
            peers = [x for x in P if x != m and not (m in FLS and x in FLS)]
            u = int(((BP[m] <= 10) & (np.min(np.stack([BP[x] for x in peers]), 0) > 30)).sum())
            uniq[(m, key)] = uniq.get((m, key), 0) + u
for m in sorted({k[0] for k in uniq}):
    print(f"| {m} | {uniq.get((m, 'A'), 0)} | {uniq.get((m, 'B'), 0)} |")

cols = ["rule", "rel", "key", "gene", "gene_entrez", "gene_rdeg", "compound", "compound_db", "n_answers"]
cols += [c for c in (rows[0] if rows else {}) if c not in cols]
with open(f"{OUT_DIR}/examples{TAG}.tsv", "w") as fh:
    fh.write("\t".join(cols) + "\n")
    for rw in rows:
        fh.write("\t".join(str(rw.get(c, "")) for c in cols) + "\n")
print(f"wrote {OUT_DIR}/examples{TAG}.tsv: {len(rows)} rows")
for rule in ("A_flpp_only", "B_metapath_only"):
    sub = [x for x in rows if x["rule"] == rule]
    print(f"\n{rule}: {len(sub)} examples "
          f"({sum(1 for x in sub if x['key'] == 'A')} on key A, {sum(1 for x in sub if x['key'] == 'B')} on key B)")
    for x in sub[:12]:
        print(f"  {x['rel']}/{x['key']} {x['gene']:12s} rdeg={x['gene_rdeg']:3d} -> {x['compound'][:34]:34s} "
              f"FL {[x[f'rank_{m}'] for m in FLS]}  mp={x.get('rank_mp_coperturb')} "
              f"pop={x.get('rank_pop')} nn={x.get('rank_nncopy')} pprrw={x.get('rank_pprrw')} fam={x.get('rank_famcopy')}")
