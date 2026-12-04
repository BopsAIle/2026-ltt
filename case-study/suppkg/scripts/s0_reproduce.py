"""Step 0: reload each checkpoint, recompute full filtered test ranks, compare with the logged numbers,
and save the per-query rank array to out/ranks_{model}_seed{S}.npz.

usage: s0_reproduce.py --model flplus|klar|pop --seed 42
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

from cs_common import OUT_DIR, ROOT, get_kg, ranks_path

TOL = 1e-3


def slice_mrr(kg, ranks):
    """MRR per slice c1..c4 (both directions) like fuselinker_plus.evaluate.evaluate."""
    te = kg.test
    n_seen = kg.seen[te[:, 0]].astype(int) + kg.seen[te[:, 2]].astype(int)
    masks = {"c1_train_seen": n_seen == 2, "c2_one_seen": n_seen == 1, "c3_both_unseen": n_seen == 0,
             "c4_overall": np.ones(len(te), bool)}
    rr = 1.0 / ranks
    return {k: float(rr[np.r_[m, m]].mean()) for k, m in masks.items()}


def logged(model, seed):
    if model == "flplus":
        p = f"{ROOT}/fuselinker_plus/runs/suppkg_v1/alt-gate_hybrid_pubmedbert_rich/seed{seed}_iter1b600/test_results.json"
        rows = json.load(open(p))
        out = {r["slice"]: r["MRR"] for r in rows if r.get("protocol") == "full"}
        out["gamma_all"] = rows[0].get("gamma_all")
        out["gamma_deg_le2"] = rows[0].get("gamma_deg_le2")
        return out, p
    if model == "klar":
        p = f"{ROOT}/klar/output/suppkg_v1/results_suppkg_v1_slices.json"
        d = json.load(open(p))["per_seed"]["pubmedbert"][str(seed)]
        return {k: v["mrr"] for k, v in d.items()}, p
    # popularity: evalview/popbase.py output (suppkg_v1.json), rounded to 4 d.p.
    return {"c4_overall": 0.0610, "c2_one_seen": 0.0461, "c1_train_seen": 0.0618}, "evalview/popbase.py suppkg_v1.json (rounded)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["flplus", "klar", "pop"])
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    t0 = time.time()
    kg = get_kg()
    from adapters import make

    ad = make(a.model, a.seed)
    ranks = ad.full_test_ranks()
    assert ranks.shape == (2 * len(kg.test),)
    got = slice_mrr(kg, ranks)
    diag = ad.diag() if hasattr(ad, "diag") else {}
    got.update({k: diag[k] for k in ("gamma_all", "gamma_deg_le2") if k in diag})
    ref, ref_src = logged(a.model, a.seed)
    tol = 5e-4 if a.model == "pop" else TOL      # pop reference is rounded to 4 d.p.
    cmp = {}
    ok = True
    for k, v in ref.items():
        if v is None or k not in got:
            continue
        d = got[k] - v
        cmp[k] = {"logged": v, "reproduced": got[k], "delta": d, "ok": abs(d) <= tol}
        ok &= abs(d) <= tol
    np.savez_compressed(ranks_path(a.model, a.seed), ranks=ranks, triples=kg.test, train_degree=kg.train_degree)
    res = {"model": a.model, "seed": a.seed, "reference": ref_src, "all_ok": bool(ok), "compare": cmp,
           "reproduced": got, "ckpt": getattr(ad, "ckpt_meta", None), "seconds": round(time.time() - t0, 1)}
    path = f"{OUT_DIR}/reproduce_check.json"
    allres = json.load(open(path)) if os.path.exists(path) else {}
    allres[f"{a.model}_seed{a.seed}" if a.model != "pop" else "pop"] = res
    json.dump(allres, open(path, "w"), indent=1)
    print(f"[{a.model} seed{a.seed}] all_ok={ok}  ({res['seconds']} s)")
    for k, c in cmp.items():
        print(f"  {k:16s} logged={c['logged']:.4f} reproduced={c['reproduced']:.4f} delta={c['delta']:+.5f} {'OK' if c['ok'] else 'MISMATCH'}")


if __name__ == "__main__":
    main()
