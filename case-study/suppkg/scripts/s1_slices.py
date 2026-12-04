"""Step 1: context table -- MRR by slice and by whether the ANSWER of a c2 query is the unseen node.

c2_answer_seen : one endpoint unseen, and the query asks for the SEEN endpoint  (e.g. (colostrinin, TREATS, ?) -> AD)
c2_answer_new  : one endpoint unseen, and the query asks for the UNSEEN endpoint (e.g. (?, TREATS, AD) -> colostrinin)
Also: MRR over all queries by train degree of the answer (<=2, 3-10, >10).
Reads out/ranks_*.npz written by s0_reproduce.py. Writes out/slices_c2_direction.tsv (+ prints markdown).
"""
from __future__ import annotations

import numpy as np

from cs_common import MODEL_LABEL, OUT_DIR, SEEDS, get_kg, load_ranks, write_tsv


def masks(kg):
    te = kg.test
    hs, ts = kg.seen[te[:, 0]], kg.seen[te[:, 2]]
    ans = np.r_[te[:, 0], te[:, 2]]                      # head queries answer h, tail queries answer t
    both = np.r_[hs & ts, hs & ts]
    one = np.r_[hs ^ ts, hs ^ ts]
    dA = kg.train_degree[ans]
    return {
        "c4_overall": np.ones_like(both),
        "c1_train_seen": both,
        "c2_one_seen": one,
        "c2_answer_seen": one & kg.seen[ans],
        "c2_answer_new": one & ~kg.seen[ans],
        "ans_deg<=2": dA <= 2,
        "ans_deg3-10": (dA >= 3) & (dA <= 10),
        "ans_deg>10": dA > 10,
    }


def main():
    kg = get_kg()
    M = masks(kg)
    cols = list(M)
    rows = []
    for model in ("flplus", "klar", "pop"):
        seeds = SEEDS if model != "pop" else (None,)
        per = []
        for s in seeds:
            rr = 1.0 / load_ranks(model, s or 42)
            per.append({k: float(rr[m].mean()) for k, m in M.items()})
            rows.append({"model": MODEL_LABEL[model], "seed": s if s else "-", **{k: f"{per[-1][k]:.4f}" for k in cols}})
        if len(per) > 1:
            rows.append({"model": MODEL_LABEL[model], "seed": "mean",
                         **{k: f"{np.mean([p[k] for p in per]):.4f}" for k in cols}})
    rows.append({"model": "n_queries", "seed": "", **{k: int(m.sum()) for k, m in M.items()}})
    write_tsv(f"{OUT_DIR}/slices_c2_direction.tsv", rows, ["model", "seed"] + cols)
    print("| model | seed | " + " | ".join(cols) + " |")
    print("|---|---|" + "---|" * len(cols))
    for r in rows:
        print(f"| {r['model']} | {r['seed']} | " + " | ".join(str(r[c]) for c in cols) + " |")


if __name__ == "__main__":
    main()
