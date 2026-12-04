"""Build the `primekg` dataset from raw PrimeKG (`kg.csv` and `nodes.tab`).

Rules (matching build_suppkg_v1.py & hetionet_aligned):
  * 30 relations from `kg.csv`; node ID = string of `node_index` ('0'..'129374');
  * drop self-loops;
  * PrimeKG `kg.csv` stores every edge in both directions:
      - heterogenous relations (different endpoint node_types): canonical direction keeps
        the first-half orientation (`x_type == CANONICAL_HEAD_TYPE[r]`);
      - homogeneous relations (`protein_protein`, `drug_drug`, and same-type `parent-child`
        relations where `kg.csv` duplicates both directions): stored once per unordered pair
        with `(min_id, r, max_id)` or first-seen canonical direction so `(h, r, t)` and `(t, r, h)`
        never both appear;
  * group all triples by UNORDERED node pair `{h, t}`, split pairs 80/10/10 with seed 42
    (zero exact, reverse, or same-pair leak between train, valid, and test);
  * keep valid/test triples whose nodes never occur in train (reported as `c2_one_seen` / `c3_both_unseen`).

Usage:
  python -m fuselinker_plus.embeddings.build_primekg [--overwrite]
Writes FuseLinker2026/fuselinker/primekg/{train,valid,test}.tsv, entity/relation pickles,
fp_build_stats.json, README.md.
"""
from __future__ import annotations

import argparse
import collections
import json
import pickle
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .common import RAW, dataset_dir, first_appearance_order, md5_file

DATASET = "primekg"
SOURCE_KG = RAW / "primekg" / "kg.csv"
SOURCE_NODES = RAW / "primekg" / "nodes.tab"

# Symmetric relations (same-type undirected interactions in PrimeKG)
SYMMETRIC = frozenset({
    "protein_protein",
    "drug_drug",
})

# Homogeneous parent-child relations in PrimeKG (first appearance in kg.csv is child -> parent,
# second appearance is parent -> child; we keep only the first-seen orientation per unordered pair
# and mark any mutual pair in the first half canonical by (min, max) so zero reverse pairs exist)
HOMOGENEOUS_DIRECTED = frozenset({
    "anatomy_anatomy",
    "bioprocess_bioprocess",
    "cellcomp_cellcomp",
    "disease_disease",
    "exposure_exposure",
    "molfunc_molfunc",
    "pathway_pathway",
    "phenotype_phenotype",
})

# Canonical head x_type for heterogeneous relations (matches the first half of kg.csv)
CANONICAL_HEAD_TYPE = {
    "anatomy_protein_absent": "gene/protein",
    "anatomy_protein_present": "gene/protein",
    "bioprocess_protein": "gene/protein",
    "cellcomp_protein": "gene/protein",
    "contraindication": "drug",
    "disease_phenotype_negative": "disease",
    "disease_phenotype_positive": "disease",
    "disease_protein": "gene/protein",
    "drug_effect": "drug",
    "drug_protein": "drug",
    "exposure_bioprocess": "exposure",
    "exposure_cellcomp": "exposure",
    "exposure_disease": "exposure",
    "exposure_molfunc": "exposure",
    "exposure_protein": "exposure",
    "indication": "drug",
    "molfunc_protein": "gene/protein",
    "off-label use": "drug",
    "pathway_protein": "gene/protein",
    "phenotype_protein": "gene/protein",
}


def load_and_normalize() -> tuple[list[tuple[str, str, str]], dict]:
    t0 = time.time()
    df = pd.read_csv(
        SOURCE_KG,
        usecols=["relation", "x_index", "x_type", "y_index", "y_type"],
        dtype={"relation": str, "x_index": int, "x_type": str, "y_index": int, "y_type": str},
        low_memory=False,
    )
    raw_rows = len(df)
    self_loops = int((df["x_index"] == df["y_index"]).sum())
    df = df[df["x_index"] != df["y_index"]]

    # Fast vectorized orientation per relation type
    rels = df["relation"].to_numpy()
    x_idx = df["x_index"].to_numpy()
    y_idx = df["y_index"].to_numpy()
    x_typ = df["x_type"].to_numpy()

    triples_list: list[tuple[str, str, str]] = []
    seen_triple: set[tuple[int, str, int]] = set()
    # For homogeneous directed relations, track unordered pairs per relation so reverse duplicates are dropped
    seen_homog_pair: set[tuple[str, int, int]] = set()

    for r, x, y, xt in zip(rels, x_idx, y_idx, x_typ):
        if r in SYMMETRIC:
            h, t = (x, y) if x < y else (y, x)
            key = (h, r, t)
            if key not in seen_triple:
                seen_triple.add(key)
                triples_list.append((str(h), r, str(t)))
        elif r in HOMOGENEOUS_DIRECTED:
            u, v = (x, y) if x < y else (y, x)
            pkey = (r, u, v)
            if pkey not in seen_homog_pair:
                seen_homog_pair.add(pkey)
                seen_triple.add((x, r, y))
                triples_list.append((str(x), r, str(y)))
        else:
            head_t = CANONICAL_HEAD_TYPE[r]
            h, t = (x, y) if xt == head_t else (y, x)
            key = (h, r, t)
            if key not in seen_triple:
                seen_triple.add(key)
                triples_list.append((str(h), r, str(t)))

    elapsed = round(time.time() - t0, 1)
    print(f"[primekg] normalized {raw_rows} raw rows -> {len(triples_list)} canonical triples in {elapsed}s", flush=True)
    return triples_list, {"raw_rows": raw_rows, "self_loops_dropped": self_loops}


def split_by_pair(triples: list[tuple[str, str, str]], seed: int = 42, frac=(0.8, 0.1, 0.1)):
    """Assign every unordered node pair (with all its triples) to one split (80/10/10, seed 42)."""
    groups: dict[tuple[int, int], list[tuple[str, str, str]]] = {}
    for h, r, t in triples:
        hi, ti = int(h), int(t)
        pair = (hi, ti) if hi < ti else (ti, hi)
        groups.setdefault(pair, []).append((h, r, t))
    pairs = sorted(groups.keys())
    random.Random(seed).shuffle(pairs)
    n_tr = round(frac[0] * len(pairs))
    n_va = round(frac[1] * len(pairs))
    cuts = (pairs[:n_tr], pairs[n_tr:n_tr + n_va], pairs[n_tr + n_va:])
    return tuple([tr for p in part for tr in groups[p]] for part in cuts)


def leak_report(train, other) -> dict:
    tr = set(train)
    tr_pairs = {(min(int(h), int(t)), max(int(h), int(t))) for h, _, t in train}
    tr_nodes = {x for h, _, t in train for x in (h, t)}
    unseen = {x for h, _, t in other for x in (h, t)} - tr_nodes
    return {
        "triples": len(other),
        "exact": sum(x in tr for x in other),
        "reverse": sum((t, r, h) in tr for h, r, t in other),
        "same_pair": sum((min(int(h), int(t)), max(int(h), int(t))) in tr_pairs for h, _, t in other),
        "unseen_node_triples": sum(h in unseen or t in unseen for h, _, t in other),
        "unseen_nodes": len(unseen),
    }


def degree_hist(train) -> dict:
    deg = collections.Counter(x for h, _, t in train for x in (h, t))
    bins = [(1, 1), (2, 2), (3, 5), (6, 10), (11, 50), (51, 500), (501, 10 ** 9)]
    v = np.array(list(deg.values()))
    out = {f"{a}-{b}" if b < 10 ** 9 else f">{a - 1}": int(((v >= a) & (v <= b)).sum()) for a, b in bins}
    out.update(max=int(v.max()), median=float(np.median(v)), mean=float(v.mean()))
    return out


def write_tsv(path: Path, rows) -> None:
    with open(path, "w") as f:
        for h, r, t in rows:
            f.write(f"{h}\t{r}\t{t}\n")


def write_index(d: Path, train, valid, test) -> None:
    ents = first_appearance_order([train, valid, test])
    rels = list(dict.fromkeys(r for rows in (train, valid, test) for _, r, _ in rows))
    e2i = {e: i for i, e in enumerate(ents)}
    r2i = {("head", r, "tail"): i for i, r in enumerate(rels)}
    for name, obj in (
        ("entity2index", e2i),
        ("index2entity", {i: e for e, i in e2i.items()}),
        ("relation2index", r2i),
        ("index2relation", {i: k for k, i in r2i.items()}),
    ):
        with open(d / f"{name}.pkl", "wb") as f:
            pickle.dump(obj, f, protocol=4)


def build(overwrite: bool = False) -> dict:
    out_dir = dataset_dir(DATASET)
    if out_dir.exists() and any(out_dir.iterdir()) and not overwrite:
        raise SystemExit(f"{out_dir} is not empty; pass --overwrite")
    out_dir.mkdir(parents=True, exist_ok=True)

    triples, norm_info = load_and_normalize()
    train, valid, test = split_by_pair(triples, seed=42)

    write_tsv(out_dir / "train.tsv", train)
    write_tsv(out_dir / "valid.tsv", valid)
    write_tsv(out_dir / "test.tsv", test)
    write_index(out_dir, train, valid, test)

    nodes = first_appearance_order([train, valid, test])
    rels = sorted({r for _, r, _ in triples})
    rel_counts = {
        s: dict(collections.Counter(r for _, r, _ in rows))
        for s, rows in (("train", train), ("valid", valid), ("test", test))
    }
    stats = {
        "source_kg": str(SOURCE_KG.relative_to(RAW.parents[1])),
        "source_kg_md5": md5_file(SOURCE_KG),
        "source_nodes": str(SOURCE_NODES.relative_to(RAW.parents[1])),
        "source_nodes_md5": md5_file(SOURCE_NODES),
        "relations": rels,
        "num_relations": len(rels),
        "symmetric": sorted(SYMMETRIC),
        "homogeneous_directed": sorted(HOMOGENEOUS_DIRECTED),
        "seed": 42,
        "split": [0.8, 0.1, 0.1],
        "raw_rows": norm_info["raw_rows"],
        "self_loops_dropped": norm_info["self_loops_dropped"],
        "triples_after_merge": len(triples),
        "nodes": len(nodes),
        "pairs": len({(min(int(h), int(t)), max(int(h), int(t))) for h, _, t in triples}),
        "split_triples": {"train": len(train), "valid": len(valid), "test": len(test)},
        "train_nodes": len({x for h, _, t in train for x in (h, t)}),
        "relation_counts": rel_counts,
        "leak": {"valid": leak_report(train, valid), "test": leak_report(train, test)},
        "train_degree": degree_hist(train),
    }
    with open(out_dir / "fp_build_stats.json", "w") as f:
        json.dump(stats, f, indent=1)
    (out_dir / "README.md").write_text(readme(stats))
    return stats


def readme(s: dict) -> str:
    L = [
        "# primekg",
        "",
        "Built by `fuselinker_plus/embeddings/build_primekg.py` from Harvard Dataverse PrimeKG "
        f"(`{s['source_kg']}`, md5 `{s['source_kg_md5']}`).",
        "",
        f"- {s['num_relations']} relations; {s['nodes']} nodes (`node_index` 0..129374).",
        f"- raw edges: {s['raw_rows']} -> deduplicated canonical triples: {s['triples_after_merge']}.",
        f"- split 80/10/10 by unordered node pair, seed {s['seed']}: a pair's triples never cross splits.",
        "",
        "| | train | valid | test |",
        "|---|---|---|---|",
        f"| triples | {s['split_triples']['train']} | {s['split_triples']['valid']} | {s['split_triples']['test']} |",
        f"| triples with a node unseen in train | – | {s['leak']['valid']['unseen_node_triples']} | {s['leak']['test']['unseen_node_triples']} |",
        f"| nodes unseen in train | – | {s['leak']['valid']['unseen_nodes']} | {s['leak']['test']['unseen_nodes']} |",
        "",
        "Leak vs train (must be 0): "
        + ", ".join(
            f"{sp} exact/reverse/same_pair = {s['leak'][sp]['exact']}/{s['leak'][sp]['reverse']}/{s['leak'][sp]['same_pair']}"
            for sp in ("valid", "test")
        ),
        "",
    ]
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--overwrite", action="store_true")
    s = build(ap.parse_args().overwrite)
    print(json.dumps({k: v for k, v in s.items() if k != "relation_counts"}, indent=1))


if __name__ == "__main__":
    main()
