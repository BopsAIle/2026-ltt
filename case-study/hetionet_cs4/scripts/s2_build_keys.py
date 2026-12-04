"""Step 2: build the two evaluation sets and run the pre-registered go/no-go check.

Key A (internal, LINCS): test CuG/CdG edges, gene -> compound direction. Candidates = all Compound nodes,
filtered against every known (gene, rel) compound in train+valid+test except the answer itself.

Key B-novel (independent, literature): CTD human-curated (gene, compound) pairs in the SAME direction for
which Hetionet has no such edge anywhere (train/valid/test). Candidates = all Compound nodes minus the
compounds Hetionet already links to that gene with that relation. Genes must have train degree > 0.

Pre-registered sensitivity variant: with CS4_PMIN set (and CS4_TAG naming the output), key B keeps
only pairs whose EVERY supporting PMID is >= CS4_PMIN. CS4_PMIN=29300000 is roughly "published 2018 or
later", i.e. after Hetionet v1.0, which makes the external key genuinely prospective. Key A is
untouched by the filter, so the variant file still carries the same LINCS test edges.

Writes out/keys<CS4_TAG>.npz and out/s2_keys<CS4_TAG>.txt
"""
from __future__ import annotations

import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, "/home/anhlq/Documents/2026-ltt/case-study/hetionet_cs4/scripts")
from cs4_common import OUT_DIR, RELS, get_kg

TAG = os.environ.get("CS4_TAG", "")
PMIN = int(os.environ.get("CS4_PMIN", "0"))
LOG = open(f"{OUT_DIR}/s2_keys{TAG}.txt", "w")


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.write(s + "\n")


kg = get_kg()
comp = kg.compound_idx()
ctd = np.load(f"{OUT_DIR}/ctd_key.npz")
out = {"compound_idx": comp}

for rel in RELS:
    r = kg.rid(rel)
    # --- Hetionet known edges for this relation, keyed by gene (tail side is the gene)
    known = defaultdict(set)          # gene -> compounds, over train+valid+test
    tr_known = defaultdict(set)       # gene -> compounds, train only
    for h, rr, t in kg.total[kg.total[:, 1] == r].tolist():
        known[t].add(h)
    for h, rr, t in kg.train[kg.train[:, 1] == r].tolist():
        tr_known[t].add(h)

    # --- Key A: test edges, gene->compound queries
    te = kg.test[kg.test[:, 1] == r]
    a_g, a_c = te[:, 2].astype(np.int64), te[:, 0].astype(np.int64)
    say(f"\n=== {rel} ===")
    say(f"Key A (LINCS test edges): {len(a_g)} pairs, {len(set(a_g.tolist()))} distinct genes")
    out[f"{rel}_A_g"], out[f"{rel}_A_c"] = a_g, a_c

    # --- Key B-novel
    cg, cc = ctd[f"{rel}_g"], ctd[f"{rel}_c"]
    novel = np.array([c not in known.get(g, ()) for g, c in zip(cg.tolist(), cc.tolist())])
    deg_ok = kg.train_degree[cg] > 0
    keep = novel & deg_ok
    if PMIN:
        # every supporting PMID at or after the cut-off, so no pair rests on a pre-Hetionet paper
        recent = ctd[f"{rel}_pmin"] >= PMIN
        say(f"PMID filter >= {PMIN}: {int(recent.sum())} of {len(cg)} CTD pairs survive")
        keep = keep & recent
    b_g, b_c = cg[keep], cc[keep]
    npm, pmax = ctd[f"{rel}_npmid"][keep], ctd[f"{rel}_pmax"][keep]
    genes_b = sorted(set(b_g.tolist()))
    say(f"CTD human pairs {len(cg)}; already in Hetionet {int((~novel).sum())} "
        f"({(~novel).mean():.1%} overlap -> external key is largely disjoint); "
        f"gene has train edges {int(deg_ok.sum())}")
    say(f"Key B-novel: {len(b_g)} pairs over {len(genes_b)} genes "
        f"(median answers/gene {np.median(np.bincount(b_g)[genes_b]):.0f})")
    # also: genes that additionally appear as a key-A query (the overlap where both keys apply)
    both = sorted(set(genes_b) & set(a_g.tolist()))
    say(f"Genes in BOTH keys: {len(both)}")
    out[f"{rel}_B_g"], out[f"{rel}_B_c"] = b_g, b_c
    out[f"{rel}_B_npmid"], out[f"{rel}_B_pmax"] = npm, pmax
    out[f"{rel}_B_genes"] = np.array(genes_b, np.int64)
    out[f"{rel}_both_genes"] = np.array(both, np.int64)

    # base rate of blind testing: mean |answers| / |candidates| per gene
    nb = np.bincount(b_g, minlength=kg.N)
    ncand = np.array([len(comp) - len(known.get(g, ())) for g in genes_b], float)
    base = (nb[genes_b] / ncand).mean()
    say(f"Candidates per gene (median) {np.median(ncand):.0f}; blind hit rate on key B {base:.2%}")
    out[f"{rel}_B_baserate"] = np.array([base])

    GO = len(genes_b) >= 300
    say(f"GO/NO-GO (>=300 genes with a key-B answer): {'GO' if GO else 'NO-GO'}")

np.savez(f"{OUT_DIR}/keys{TAG}.npz", **out)
say("\nwrote", f"{OUT_DIR}/keys{TAG}.npz")
LOG.close()
