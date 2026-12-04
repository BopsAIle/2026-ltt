"""Step 4 (stats): paired comparison per query, so the qualitative tables sit on a quantitative footing.

For each slice (c4, c2_answer_seen, the 19 AD test triples in the tail direction, held-out INTERACTS_WITH of the
two herbs): FL++ vs Pop and FL++ vs KLaR -- wins / ties / losses on filtered rank, median rank, Wilcoxon signed-rank
p-value (two-sided). Seed 42 and mean-of-3-seeds MRR. Writes out/paired_stats.tsv.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import wilcoxon

from cs_common import OUT_DIR, SEEDS, get_kg, load_ranks, test_index, write_tsv


def main():
    kg = get_kg()
    te, E = kg.test, len(kg.test)
    hs, ts = kg.seen[te[:, 0]], kg.seen[te[:, 2]]
    ans = np.r_[te[:, 0], te[:, 2]]
    one = np.r_[hs ^ ts, hs ^ ts]
    ad, rels = kg.e2i["C0002395"], {kg.r2i["TREATS"], kg.r2i["PREVENTS"]}
    ad_tail = np.zeros(2 * E, bool)
    for i, (h, r, t) in enumerate(te.tolist()):
        if t == ad and r in rels:
            ad_tail[E + i] = True                                  # tail query (head, r, ?) -> AD
    herb = np.zeros(2 * E, bool)
    for i, (h, r, t) in enumerate(te.tolist()):
        if kg.i2r[r] == "INTERACTS_WITH" and kg.e2i["DC0872895"] in (h, t) or kg.e2i["DC0813171"] in (h, t) and kg.i2r[r] == "INTERACTS_WITH":
            herb[i] = herb[E + i] = True
    slices = {"c4_overall": np.ones(2 * E, bool), "c2_answer_seen": one & kg.seen[ans],
              "AD_19_tail_queries": ad_tail, "herb_heldout_INTERACTS_WITH": herb}
    R = {(m, s): load_ranks(m, s) for m in ("flplus", "klar") for s in SEEDS}
    R[("pop", 42)] = load_ranks("pop")
    rows = []
    for name, m in slices.items():
        fl = R[("flplus", 42)][m]
        for other in ("pop", "klar"):
            o = R[(other, 42)][m]
            w, t, l = int((fl < o).sum()), int((fl == o).sum()), int((fl > o).sum())
            p = float(wilcoxon(fl, o).pvalue) if (fl != o).sum() >= 5 else float("nan")
            rows.append({
                "slice": name, "n_queries": int(m.sum()), "vs": other,
                "FL_wins": w, "ties": t, "FL_losses": l,
                "median_rank_FL": float(np.median(fl)), f"median_rank_other": float(np.median(o)),
                "MRR_FL_s42": round(float((1 / fl).mean()), 4), "MRR_other_s42": round(float((1 / o).mean()), 4),
                "MRR_FL_mean3": round(float(np.mean([(1 / R[("flplus", s)][m]).mean() for s in SEEDS])), 4),
                "MRR_other_mean3": round(float(np.mean([(1 / R[(other, s if other == "klar" else 42)][m]).mean()
                                                         for s in (SEEDS if other == "klar" else (42,))])), 4),
                "wilcoxon_p": p,
            })
    write_tsv(f"{OUT_DIR}/paired_stats.tsv", rows, list(rows[0]))
    for r in rows:
        print(r)
    # held-out herb edges, per model
    for i in np.where(herb[:E])[0]:
        h, r, t = te[i]
        print(kg.name(h), kg.i2r[r], kg.name(t), {m: (R[(m, 42)][i], R[(m, 42)][E + i]) for m in ("flplus", "klar", "pop")},
              "(head-query rank, tail-query rank)")


if __name__ == "__main__":
    main()
