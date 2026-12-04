"""Step 7: stratified analysis of the step-4/5 metric files. Reads only, writes out/strata_<REL>.md|csv.

Three things the flat tables of s6 cannot show:
 1. HEADLINE. Strata by the gene's train degree IN THE QUERY RELATION. The co-perturbation metapath
    (gene -> compound -> gene -> compound) needs at least one such edge to count any path at all, so
    rdeg == 0 is exactly the regime where the unlearned winner of key A has no signal. This stratum is
    POST HOC: it was chosen after seeing the flat result, and is reported as exploratory.
 2. Degree hygiene (Cattaneo et al. 2024): the same deltas by total train degree of the gene and by
    how many answers the gene has, because pooled numbers hide both.
 3. Promiscuity: the train degree of the compounds each model actually puts in its top 10 / top 100,
    plus the degree-matched AUROC inside each stratum (the formal control the pre-registration asks
    for; negatives are drawn from the positive's own compound-degree decile in metrics.py).

usage: s7_strata.py [REL ...]
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cs4_common import OUT_DIR, RELS, SEEDS, get_kg, load_scored
from stats import idx, pair_mrr, paired

RELS_RUN = sys.argv[1:] or list(RELS)
TAG = os.environ.get("CS4_TAG", "")
FLS = [f"flpp_s{s}" for s in SEEDS]
# the metrics a stratum is judged on: filtered MRR per gene, and the two screening metrics
METRICS = [("mrr_gene_strict", "MRR filtered"), ("p10", "P@10"), ("p100", "P@100")]

kg = get_kg()
rows_csv = []


def fl_mean(Z, key, field):
    return np.mean([Z[f"{key}__{m}__{field}"] for m in FLS], 0)


def auroc_matched(Z, key, m, mask):
    w, t, n = Z[f"{key}__{m}__mpair"][mask].sum(0)
    return (w + 0.5 * t) / max(n, 1)


def auroc_ci(Z, key, m, mask, nb=2000, seed=0):
    """Degree-matched AUROC with a 95% interval, resampling genes. 0.5 = cannot tell a true pair from
    a negative drawn from the same compound-degree decile, which is the control Na & Kim ask for."""
    M = Z[f"{key}__{m}__mpair"][mask].astype(float)       # per gene: (wins, ties, n_pairs)
    I = idx(len(M), nb, seed)
    num = (M[:, 0] + 0.5 * M[:, 1])[I].sum(1)
    den = np.maximum(M[:, 2][I].sum(1), 1)
    bs = num / den
    return auroc_matched(Z, key, m, mask), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


for REL in RELS_RUN:
    Z, models = load_scored(REL, TAG)
    r = kg.rid(REL)
    tr = kg.train
    # degree of each gene in the query relation (tail side) on the TRAIN graph only
    rdeg = np.zeros(kg.N)
    np.add.at(rdeg, tr[tr[:, 1] == r, 2], 1)
    # degree of each compound in the query relation (head side), for the promiscuity section
    cdeg = np.zeros(kg.N)
    np.add.at(cdeg, tr[tr[:, 1] == r, 0], 1)
    KEYS = np.load(f"{OUT_DIR}/keys{TAG}.npz")
    comp = kg.compound_idx()
    cdeg_c = cdeg[comp]

    MD = [f"\n# {REL}: strata (gene -> compound, {'down' if REL == 'CdG' else 'up'}-regulation)",
          "\nFL++ = mean of 3 seeds. CI = 95% paired bootstrap over genes (2,000 resamples, shared",
          "resample matrix, seed 0). 'worst seed' = the smallest per-seed delta, the pre-registration's",
          "3-seed requirement. Rank convention = filtered (co-positives removed), the convention of the",
          "earlier niche tables.",
          "\n**The rdeg strata are POST HOC** (chosen after the flat key-A result), so they are",
          "exploratory evidence, not a pre-registered test."]

    for key, klabel in (("A", "Key A - LINCS test edges (internal)"),
                        ("B", "Key B - CTD literature-curated, novel (external)")):
        g = Z[f"{key}__{FLS[0]}__gene"]
        d, dt = rdeg[g], kg.train_degree[g]
        npos = Z[f"{key}__{FLS[0]}__npos"]
        # self-check: the filtered rank can only be better (>=) than the retrieval rank
        for m in models:
            if f"{key}__{m}__mrr_gene_strict" in Z:
                assert (Z[f"{key}__{m}__mrr_gene_strict"] + 1e-12
                        >= Z[f"{key}__{m}__mrr_gene"]).all(), f"{REL}/{key}/{m}: strict < loose"
        qt = np.quantile(dt, [0.25, 0.5, 0.75])
        STRATA = [("rdeg=0", d == 0), ("rdeg=1-2", (d >= 1) & (d <= 2)),
                  ("rdeg=3-9", (d >= 3) & (d <= 9)), ("rdeg>=10", d >= 10),
                  ("totdeg Q1", dt <= qt[0]), ("totdeg Q2", (dt > qt[0]) & (dt <= qt[1])),
                  ("totdeg Q3", (dt > qt[1]) & (dt <= qt[2])), ("totdeg Q4", dt > qt[2]),
                  ("npos=1", npos == 1), ("npos=2-3", (npos >= 2) & (npos <= 3)),
                  ("npos>=4", npos >= 4)]
        n_rdeg = sum(int(m.sum()) for lab, m in STRATA if lab.startswith("rdeg"))
        assert n_rdeg == len(g), f"rdeg strata cover {n_rdeg} of {len(g)} genes"
        MD += [f"\n## {klabel}", f"\n{len(g)} genes. Gene train degree in {REL}: "
               f"median {np.median(d):.0f}; zero for {int((d == 0).sum())} genes."]

        for lab, msk in STRATA:
            n = int(msk.sum())
            if n < 20:
                MD.append(f"\n### {lab} - only {n} genes, skipped")
                continue
            MD += [f"\n### {lab} (n = {n} genes, {int(Z[f'{key}__{FLS[0]}__n_pairs'][msk].sum())} pairs)",
                   "\n| model | MRR filtered (gene) | MRR filtered (pairs) | P@10 | P@100 | median first hit | matched AUROC |",
                   "|---|---|---|---|---|---|---|"]
            for m in models:
                if f"{key}__{m}__gene" not in Z:
                    continue
                MD.append(f"| {m} | {Z[f'{key}__{m}__mrr_gene_strict'][msk].mean():.4f} | "
                          f"{pair_mrr(Z, key, m, msk, strict=True):.4f} | "
                          f"{Z[f'{key}__{m}__p10'][msk].mean():.4f} | {Z[f'{key}__{m}__p100'][msk].mean():.4f} | "
                          f"{np.median(Z[f'{key}__{m}__first_hit'][msk]):.0f} | "
                          f"{auroc_matched(Z, key, m, msk):.3f} |")
                rows_csv.append([REL, key, lab, n, m] +
                                [f"{Z[f'{key}__{m}__{f}'][msk].mean():.6f}" for f, _ in METRICS])
            MD += ["\n| baseline | " + " | ".join(f"Δ {t} [CI95]" for _, t in METRICS)
                   + " | worst seed Δ MRR filtered |",
                   "|---|" + "---|" * (len(METRICS) + 1)]
            for m in models:
                if m in FLS or f"{key}__{m}__gene" not in Z:
                    continue
                cells = []
                for f, _ in METRICS:
                    dd = paired(fl_mean(Z, key, f)[msk], Z[f"{key}__{m}__{f}"][msk])
                    cells.append(f"{dd[0]:+.4f} [{dd[1]:+.4f}, {dd[2]:+.4f}]")
                ws = min(Z[f"{key}__{s}__mrr_gene_strict"][msk].mean()
                         - Z[f"{key}__{m}__mrr_gene_strict"][msk].mean() for s in FLS)
                MD.append(f"| {m} | " + " | ".join(cells) + f" | {ws:+.4f} |")
            # verdict for this stratum, with the pre-registration's own thresholds
            losers = []
            for m in models:
                if m in FLS or f"{key}__{m}__gene" not in Z or m in ("crank_fl",):
                    continue
                dd = paired(fl_mean(Z, key, "mrr_gene_strict")[msk], Z[f"{key}__{m}__mrr_gene_strict"][msk])
                ws = min(Z[f"{key}__{s}__mrr_gene_strict"][msk].mean()
                         - Z[f"{key}__{m}__mrr_gene_strict"][msk].mean() for s in FLS)
                if not (dd[1] > 0 and ws > 0):
                    losers.append(m)
            MD.append(f"\nFL++ beats every baseline on filtered MRR (CI excludes 0, all 3 seeds): "
                      + ("**yes**" if not losers else "**no** - fails vs " + ", ".join(losers)))

        # ---- degree-matched AUROC with CI, whole key ----
        MD += [f"\n## Degree-matched AUROC, whole key ({klabel})",
               "\nOne negative per true pair, drawn from the true compound's own train-degree decile",
               "(metrics.py). 0.5 = no separation at all. CI = bootstrap over genes.",
               "\n| model | matched AUROC [CI95] |", "|---|---|"]
        allm = np.ones(len(g), bool)
        for m in models:
            if f"{key}__{m}__mpair" not in Z:
                continue
            a, lo, hi = auroc_ci(Z, key, m, allm)
            MD.append(f"| {m} | {a:.3f} [{lo:.3f}, {hi:.3f}]"
                      + (" **= chance**" if lo <= 0.5 <= hi else "") + " |")

        # ---- promiscuity: what degree of compound does each model actually surface? ----
        MD += [f"\n## Promiscuity of the top of the list ({klabel})",
               "\nTrain degree of the compounds each model puts first, in the query relation itself.",
               f"\nFor reference, the true answers of this key sit at median train degree "
               f"{np.median(cdeg[KEYS[f'{REL}_{key}_c']]):.0f} (compound side, {REL}).",
               "\n| model | median cdeg top-10 | median cdeg top-100 |",
               "|---|---|---|"]
        for m in models:
            if f"{key}__{m}__top100" not in Z:
                continue
            T = Z[f"{key}__{m}__top100"].astype(np.int64)
            t10 = T[:, :10]
            v10 = cdeg_c[t10[t10 >= 0]]
            v100 = cdeg_c[T[T >= 0]]
            MD.append(f"| {m} | {np.median(v10):.0f} | {np.median(v100):.0f} |")
        MD += ["\nMost frequent compounds in the top-10, FL++(s42) vs mp_coperturb vs pop:"]
        for m in (FLS[0], "mp_coperturb", "pop"):
            if f"{key}__{m}__top100" not in Z:
                continue
            T = Z[f"{key}__{m}__top100"].astype(np.int64)[:, :10]
            cnt = np.bincount(T[T >= 0], minlength=len(comp))
            top = np.argsort(-cnt)[:10]
            MD.append(f"- {m}: " + ", ".join(f"{kg.name_of[int(comp[c])]} ({cnt[c]})" for c in top))

        # ---- top-100 overlap inside the headline stratum ----
        msk0 = d == 0
        if msk0.sum() >= 20:
            MD.append(f"\nTop-100 Jaccard inside rdeg=0 (n={int(msk0.sum())}), FL++(s42) vs:")
            for m in ("mp_coperturb", "pprrw", "nncopy", "pop"):
                if f"{key}__{m}__top100" not in Z:
                    continue
                TA = Z[f"{key}__{FLS[0]}__top100"][msk0].astype(np.int64)
                TB = Z[f"{key}__{m}__top100"][msk0].astype(np.int64)
                OA = np.zeros((int(msk0.sum()), len(comp) + 1), bool)
                OB = np.zeros_like(OA)
                np.put_along_axis(OA, TA + 1, True, 1)
                np.put_along_axis(OB, TB + 1, True, 1)
                OA[:, 0] = OB[:, 0] = False
                MD.append(f"- {m}: {np.mean((OA & OB).sum(1) / np.maximum((OA | OB).sum(1), 1)):.3f}")

    open(f"{OUT_DIR}/strata{TAG}_{REL}.md", "w").write("\n".join(MD) + "\n")
    print("\n".join(MD))
    print(f"\nwrote {OUT_DIR}/strata{TAG}_{REL}.md")

with open(f"{OUT_DIR}/strata{TAG}.csv", "w") as fh:
    fh.write("rel,key,stratum,n_genes,model," + ",".join(f for f, _ in METRICS) + "\n")
    for rw in rows_csv:
        fh.write(",".join(str(x) for x in rw) + "\n")
print(f"wrote {OUT_DIR}/strata{TAG}.csv")
