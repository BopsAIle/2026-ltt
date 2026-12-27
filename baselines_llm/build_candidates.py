"""Build deterministic shared N_cand=100 filtered candidate sets across all 4 KGs.

Run with FuseLinker2026/.venv/bin/python so it loads exact splits via fuselinker_plus.data.load_kg.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fuselinker_plus import data as fdata  # noqa: E402
from fuselinker_plus.evaluate import _known_index  # noqa: E402
from baselines_llm.common import CAND_DIR, DATASETS, candidate_path  # noqa: E402


def build_for_dataset(ds: str, n_cand: int = 100, n_queries: int = 3000, seed: int = 42) -> Path:
    kg = fdata.load_kg(ds)
    N = int(kg.num_nodes)
    test_triples = np.asarray(kg.test_data, dtype=np.int64)
    total_triples = np.asarray(kg.total_data, dtype=np.int64)

    # Align PrimeKG with the exact 50,000 test subset used in FL-MoE/PrismLink-Lite
    if ds == "primekg" and len(test_triples) > 50000:
        idx50k = np.random.RandomState(42).choice(len(test_triples), 50000, replace=False)
        test_pool = test_triples[idx50k]
    else:
        test_pool = test_triples

    rng = np.random.default_rng(seed)
    if len(test_pool) > n_queries:
        chosen_idx = rng.choice(len(test_pool), size=n_queries, replace=False)
        chosen_idx.sort()
        selected = test_pool[chosen_idx]
        is_full = False
    else:
        selected = test_pool
        is_full = True

    Q = len(selected)
    tails_map, _ = _known_index(total_triples)
    neg_k = n_cand - 1

    candidates = np.empty((Q, n_cand), dtype=np.int64)
    gt_pos = np.empty(Q, dtype=np.int64)

    for qi in range(Q):
        h, r, t = int(selected[qi, 0]), int(selected[qi, 1]), int(selected[qi, 2])
        known = set(tails_map.get((h, r), ()))
        known.add(t)

        # Sample neg_k unique filtered negatives from [0, N)
        negs = []
        used = set(known)
        while len(negs) < neg_k:
            need = neg_k - len(negs)
            draw = rng.integers(0, N, size=need * 2 + 16)
            for c in draw:
                ci = int(c)
                if ci not in used:
                    used.add(ci)
                    negs.append(ci)
                    if len(negs) == neg_k:
                        break

        row = np.empty(n_cand, dtype=np.int64)
        row[0] = t
        row[1:] = negs
        perm = rng.permutation(n_cand)
        row = row[perm]
        pos = int(np.where(perm == 0)[0][0])
        candidates[qi] = row
        gt_pos[qi] = pos

    CAND_DIR.mkdir(parents=True, exist_ok=True)
    out_p = candidate_path(ds, n_cand=n_cand, n_queries=n_queries)
    np.savez_compressed(out_p, triples=selected, candidates=candidates, gt_pos=gt_pos)

    meta = {
        "dataset": ds,
        "num_nodes": N,
        "num_rels": int(kg.num_rels),
        "total_test_size": int(len(test_triples)),
        "eval_queries": int(Q),
        "is_full_test": is_full,
        "n_cand": int(n_cand),
        "seed": int(seed),
        "direction": "tail (h, r, ?)",
        "gt_pos_mean": float(gt_pos.mean()),
        "gt_pos_min": int(gt_pos.min()),
        "gt_pos_max": int(gt_pos.max()),
    }
    out_p.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[OK] {ds:18s} -> {out_p.name} | Q={Q} (full={is_full}) N_cand={n_cand} gt_pos_mean={meta['gt_pos_mean']:.2f}")
    return out_p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default=",".join(DATASETS))
    ap.add_argument("--n_cand", type=int, default=100)
    ap.add_argument("--n_queries", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    for ds in [x.strip() for x in args.datasets.split(",") if x.strip()]:
        build_for_dataset(ds, n_cand=args.n_cand, n_queries=args.n_queries, seed=args.seed)


if __name__ == "__main__":
    main()

