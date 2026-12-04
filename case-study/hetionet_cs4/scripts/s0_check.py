"""Step 0 integrity check: does this pipeline reproduce the earlier niche measurement?

The earlier run (research_notes/.../data_niche/scores_hetionet_aligned.npz, 'tc' protocol) is the source of
the "CuG +0.159 / CdG +0.141" claim this case study was built on. Here we recompute the SAME quantity
(gene->compound test queries, MRR per query) from that file and compare with key A of this case study,
so that any disagreement is visible instead of hidden.
"""
from __future__ import annotations

import sys

import numpy as np

sys.path.insert(0, "/home/anhlq/Documents/2026-ltt/case-study/hetionet_cs4/scripts")
from cs4_common import NICHE_DIR, OUT_DIR, RELS, SEEDS, get_kg

kg = get_kg()
S = np.load(f"{NICHE_DIR}/scores_hetionet_aligned.npz")
Q, RN = S["Q"], list(S["rel_names"])
MODELS = [f"flpp_s{s}" for s in SEEDS] + ["pop", "nncopy", "ppr", "pprrw", "ens", "ens3"]
out = ["# Step 0 — does this case study reproduce the earlier niche run?",
       "",
       "Earlier run: data_niche/scores_hetionet_aligned.npz, protocol tc, MRR per query (per pair).",
       "This case study, key A: same test edges, candidates = all 1,524 Compound nodes.",
       ""]
for rel in RELS:
    r = RN.index(rel)
    # gene -> compound queries = HEAD queries (the compound is the head of CdG/CuG), i.e. side 0
    ix = np.where((Q[:, 1] == r) & (Q[:, 3] == 0))[0]
    Z = np.load(f"{OUT_DIR}/scored_{rel}.npz")
    out += [f"## {rel} ({len(ix)} gene->compound test queries in the earlier file; "
            f"{int(Z['A__flpp_s42__n_pairs'].sum())} pairs here)", "",
            "| model | earlier tc MRR | this key A MRR (pairs) | diff |", "|---|---|---|---|"]
    for m in MODELS:
        old = (1 / S[f"{m}__tc"][ix]).mean()
        new = Z[f"A__{m}__mrr_pairs"].sum() / Z[f"A__{m}__n_pairs"].sum()
        out.append(f"| {m} | {old:.4f} | {new:.4f} | {new - old:+.4f} |")
    out.append("")
txt = "\n".join(out)
open(f"{OUT_DIR}/s0_check.md", "w").write(txt + "\n")
print(txt)
