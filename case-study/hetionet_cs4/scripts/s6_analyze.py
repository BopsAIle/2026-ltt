"""Step 6: reduce the per-gene metric tables to the report tables, with bootstrap-by-gene CIs.

Key A = LINCS test edges (reproduces the earlier niche table). Key B = CTD literature-curated novel pairs.
Pre-registered criterion (a) on key A: FL++ Delta MRR > 0 vs every baseline, CI excludes 0, all 3 seeds.
Pre-registered criterion (b) on key B: FL++ P@100 > Pop/nncopy/PPR-rw/mp_best/rephetio_lr, CI excludes 0, all seeds.

usage: s6_analyze.py [REL ...]   -> out/results_<REL>.md + out/results_<REL>.csv
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, "/home/anhlq/Documents/2026-ltt/case-study/hetionet_cs4/scripts")
from cs4_common import OUT_DIR, RELS, SEEDS, load_scored
from stats import boot, paired, pair_mrr  # noqa: F401  (boot kept for interactive use)

# CS4_TAG selects an answer-key variant: "" = the pre-registered keys, "_post2018" = the
# CTD sensitivity key (every PMID >= 29,300,000). It only changes which files are read/written.
TAG = os.environ.get("CS4_TAG", "")

RELS_RUN = sys.argv[1:] or list(RELS)
FLS = [f"flpp_s{s}" for s in SEEDS]
# baselines the criterion must beat
CRIT_A = ["pop", "nncopy", "ppr", "pprrw", "ens", "ens3", "text", "famcopy", "mp_best",
          "mp_coperturb", "rephetio_lr"] + [f"klar_s{s}" for s in SEEDS]
CRIT_B = ["pop", "nncopy", "pprrw", "mp_best", "rephetio_lr"] + [f"klar_s{s}" for s in SEEDS]


for REL in RELS_RUN:
    Z, models = load_scored(REL, TAG)
    # Regression guard. The filtered ("strict") convention is the one the earlier niche run used
    # (data_niche/slices_hetionet_aligned_niche.csv, protocol tc). If these six numbers move, the
    # candidate set or the rank convention has drifted and no comparison with the old tables holds.
    EARLIER_TC = {"CdG": {"flpp_s42": 0.2306, "pop": 0.0653, "nncopy": 0.0904},
                  "CuG": {"flpp_s42": 0.2625, "pop": 0.0660, "nncopy": 0.1039}}
    if not TAG:
        for m, want in EARLIER_TC[REL].items():
            got = pair_mrr(Z, "A", m, strict=True)
            assert abs(got - want) < 5e-5, f"{REL}/{m}: key-A filtered MRR {got:.4f} != earlier {want:.4f}"

    MD = [f"\n# {REL}: gene -> compound, {'down' if REL == 'CdG' else 'up'}-regulation",
          f"\nmp_best (chosen on valid) = {Z['mp_best'][0]}",
          "\nvalid MRR per metapath: " + ", ".join(f"{a} {b}" for a, b in Z["mp_valid_mrr"])]
    rows = []
    for key, label in (("A", "Key A — LINCS test edges (internal)"),
                       ("B", "Key B — CTD literature-curated, novel (external)")):
        gA = {m: Z[f"{key}__{m}__gene"] for m in models if f"{key}__{m}__gene" in Z}
        ref = gA[FLS[0]]
        assert all(np.array_equal(ref, v) for v in gA.values()), "gene order differs between models"
        n_g, n_p = len(ref), int(Z[f"{key}__{FLS[0]}__n_pairs"].sum())
        base = float(Z["baserate_B"][0]) if key == "B" else np.nan
        MD += [f"\n## {label}", f"\n{n_g} genes, {n_p} true pairs, "
               f"median {np.median(Z[f'{key}__{FLS[0]}__ncand']):.0f} candidate compounds"
               + (f", blind hit rate {base:.2%}" if key == "B" else "")]
        fl_m = np.mean([pair_mrr(Z, key, m) for m in FLS])
        fl_p100 = np.mean([Z[f"{key}__{m}__p100"] for m in FLS], 0)
        fl_mg = np.mean([Z[f"{key}__{m}__mrr_gene"] for m in FLS], 0)
        fl_ap = np.mean([Z[f"{key}__{m}__ap"] for m in FLS], 0)
        fl_mgs = np.mean([Z[f"{key}__{m}__mrr_gene_strict"] for m in FLS], 0)
        tbl = ["| model | MRR (pairs) | MRR filtered | MRR (gene) | P@10 | P@100 | NNT@100 | R@100 | AP | first hit (median) | matched AUROC |",
               "|---|---|---|---|---|---|---|---|---|---|---|"]
        for m in models:
            if f"{key}__{m}__gene" not in Z:
                continue
            w, t, n = Z[f"{key}__{m}__mpair"].sum(0)
            auroc = (w + 0.5 * t) / max(n, 1)
            p100 = Z[f"{key}__{m}__p100"].mean()
            strict = Z[f'{key}__{m}__mrr_pairs_strict'].sum() / Z[f'{key}__{m}__n_pairs'].sum()
            tbl.append(f"| {m} | {pair_mrr(Z, key, m):.4f} | {strict:.4f} | {Z[f'{key}__{m}__mrr_gene'].mean():.4f} | "
                       f"{Z[f'{key}__{m}__p10'].mean():.4f} | {p100:.4f} | "
                       f"{(1 / p100 if p100 > 0 else float('inf')):.0f} | {Z[f'{key}__{m}__r100'].mean():.3f} | "
                       f"{Z[f'{key}__{m}__ap'].mean():.4f} | {np.median(Z[f'{key}__{m}__first_hit']):.0f} | {auroc:.3f} |")
            rows.append([REL, key, m, pair_mrr(Z, key, m), Z[f"{key}__{m}__mrr_gene"].mean(),
                         Z[f"{key}__{m}__p10"].mean(), p100, Z[f"{key}__{m}__r100"].mean(),
                         Z[f"{key}__{m}__ap"].mean(), np.median(Z[f"{key}__{m}__first_hit"]), auroc])
        MD += ["", *tbl]
        # paired deltas: FL++ (3-seed mean) vs each baseline
        MD += [f"\n### FL++ (mean of {len(FLS)} seeds) minus each baseline, paired bootstrap by gene",
               "\n| baseline | Δ MRR(gene) [CI95] | Δ MRR filtered [CI95] | Δ P@100 [CI95] | Δ AP [CI95] | worst seed Δ P@100 |",
               "|---|---|---|---|---|---|"]
        crit = CRIT_A if key == "A" else CRIT_B
        verdict = {}
        for m in models:
            if m in FLS or f"{key}__{m}__gene" not in Z:
                continue
            d1 = paired(fl_mg, Z[f"{key}__{m}__mrr_gene"])
            d1s = paired(fl_mgs, Z[f"{key}__{m}__mrr_gene_strict"])
            d2 = paired(fl_p100, Z[f"{key}__{m}__p100"])
            d3 = paired(fl_ap, Z[f"{key}__{m}__ap"])
            ws = min(Z[f"{key}__{s}__p100"].mean() - Z[f"{key}__{m}__p100"].mean() for s in FLS)
            MD.append(f"| {m} | {d1[0]:+.4f} [{d1[1]:+.4f}, {d1[2]:+.4f}] | {d1s[0]:+.4f} [{d1s[1]:+.4f}, {d1s[2]:+.4f}] | "
                      f"{d2[0]:+.4f} [{d2[1]:+.4f}, {d2[2]:+.4f}] | "
                      f"{d3[0]:+.4f} [{d3[1]:+.4f}, {d3[2]:+.4f}] | {ws:+.4f} |")
            if m in crit:
                ok_mrr = d1[1] > 0 and d1s[1] > 0
                ok_p100 = d2[1] > 0 and ws > 0
                verdict[m] = (ok_mrr, ok_p100)
        MD += [f"\n**Pre-registered criterion ({'a' if key == 'A' else 'b'})**: "
               + ("PASS" if all(v[0 if key == "A" else 1] for v in verdict.values()) else "FAIL")
               + " — baselines FL++ fails to beat: "
               + (", ".join(k for k, v in verdict.items() if not v[0 if key == "A" else 1]) or "none")]
        # top-100 overlap with the two baselines FL++ is accused of duplicating
        for m in ("pprrw", "nncopy", "mp_coperturb"):
            if f"{key}__{m}__top100" not in Z:
                continue
            TA = Z[f"{key}__{FLS[0]}__top100"]
            TB = Z[f"{key}__{m}__top100"]
            # one-hot over the 1,524 compound columns, then |A and B| / |A or B| per gene
            OA = np.zeros((len(ref), 1525), bool)
            OB = np.zeros((len(ref), 1525), bool)
            np.put_along_axis(OA, TA.astype(np.int64) + 1, True, 1)
            np.put_along_axis(OB, TB.astype(np.int64) + 1, True, 1)
            OA[:, 0] = False
            OB[:, 0] = False
            inter = (OA & OB).sum(1)
            uni = (OA | OB).sum(1)
            MD.append(f"- top-100 Jaccard FL++(s42) vs {m}: {np.mean(inter / np.maximum(uni, 1)):.3f}")
    open(f"{OUT_DIR}/results{TAG}_{REL}.md", "w").write("\n".join(MD) + "\n")
    with open(f"{OUT_DIR}/results{TAG}_{REL}.csv", "w") as fh:
        fh.write("rel,key,model,mrr_pairs,mrr_gene,p10,p100,r100,ap,median_first_hit,matched_auroc\n")
        for rw in rows:
            fh.write(",".join(str(x) for x in rw) + "\n")
    print("\n".join(MD))
    print(f"\nwrote {OUT_DIR}/results{TAG}_{REL}.md")
