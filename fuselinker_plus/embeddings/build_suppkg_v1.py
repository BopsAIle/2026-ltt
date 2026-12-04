"""Step 2: build the new `suppkg_v1` dataset from the original SuppKG v1 (`supp_kg.json`, 2021).

Rules (plan, step 2):
  * keep the 15 predicates of the local FuseLinker `suppkg/`; one node per CUI;
  * drop self-loops; COEXISTS_WITH / INTERACTS_WITH are symmetric -> one triple per pair, CUIs in sorted order;
  * group triples by UNORDERED node pair, split pairs 80/10/10 with seed 42 (no reverse / same-pair leak);
  * KEEP valid/test triples whose nodes never occur in train (reported as a separate subset).

Usage:  python -m fuselinker_plus.embeddings.build_suppkg_v1 [--overwrite]
Writes FuseLinker2026/fuselinker/suppkg_v1/{train,valid,test}.tsv, entity/relation pickles,
fp_provenance.tsv, fp_build_stats.json, README.md. Never touches `suppkg/`.
"""
from __future__ import annotations

import argparse
import collections
import json
import pickle
import random
from pathlib import Path

import numpy as np

from .common import RAW, dataset_dir, first_appearance_order, md5_file

RELATIONS = ("AFFECTS", "ASSOCIATED_WITH", "AUGMENTS", "CAUSES", "COEXISTS_WITH", "COMPLICATES", "DISRUPTS",
             "INHIBITS", "INTERACTS_WITH", "MANIFESTATION_OF", "PREDISPOSES", "PREVENTS", "PRODUCES",
             "STIMULATES", "TREATS")
SYMMETRIC = frozenset({"COEXISTS_WITH", "INTERACTS_WITH"})
DATASET = "suppkg_v1"
SOURCE = RAW / "suppkg_v1" / "supp_kg.json"

Triple = tuple[str, str, str]


# --------------------------------------------------------------------------- pure steps
def _clean(s) -> str:
    return " ".join(str(s).split())


def normalize(links, relations=RELATIONS) -> dict[Triple, list[tuple]]:
    """links (supp_kg.json format) -> {triple: [(pmid, conf, sentence), ...]} (insertion order = file order)."""
    keep = set(relations)
    out: dict[Triple, list[tuple]] = {}
    for l in links:
        h, t, r = l["source"], l["target"], l["key"]
        if r not in keep or h == t:
            continue
        if r in SYMMETRIC and t < h:
            h, t = t, h
        prov = out.setdefault((h, r, t), [])
        for m in l.get("relations", []):
            prov.append((m.get("pmid"), m.get("conf"), _clean(m.get("sentence", ""))))
    return out


def split_by_pair(triples, seed: int = 42, frac=(0.8, 0.1, 0.1)):
    """Assign every unordered node pair (with all its triples) to one split. Deterministic given seed."""
    groups: dict[frozenset, list[Triple]] = {}
    for tr in sorted(triples):
        groups.setdefault(frozenset((tr[0], tr[2])), []).append(tr)
    pairs = sorted(groups, key=lambda p: tuple(sorted(p)))
    random.Random(seed).shuffle(pairs)
    n_tr = round(frac[0] * len(pairs))
    n_va = round(frac[1] * len(pairs))
    cuts = (pairs[:n_tr], pairs[n_tr:n_tr + n_va], pairs[n_tr + n_va:])
    return tuple([tr for p in part for tr in groups[p]] for part in cuts)


def leak_report(train, other) -> dict:
    """Leak counts of `other` (valid or test) against train."""
    tr = set(train)
    tr_pairs = {frozenset((h, t)) for h, _, t in train}
    tr_nodes = {x for h, _, t in train for x in (h, t)}
    unseen = {x for h, _, t in other for x in (h, t)} - tr_nodes
    return {
        "triples": len(other),
        "exact": sum(x in tr for x in other),
        "reverse": sum((t, r, h) in tr for h, r, t in other),
        "same_pair": sum(frozenset((h, t)) in tr_pairs for h, _, t in other),
        "unseen_node_triples": sum(h in unseen or t in unseen for h, _, t in other),
        "unseen_nodes": len(unseen),
    }


def tag(train, rows):
    tr = set(train)
    tr_pairs = {frozenset((h, t)) for h, _, t in train}
    tr_nodes = {x for h, _, t in train for x in (h, t)}
    out = []
    for h, r, t in rows:
        if (t, r, h) in tr:
            out.append("reverse")
        elif frozenset((h, t)) in tr_pairs:
            out.append("same_pair")
        elif h not in tr_nodes or t not in tr_nodes:
            out.append("unseen")
        else:
            out.append("clean")
    return out


def trivial_baselines(train, valid, test, node_type: dict[str, str], seed: int = 0) -> dict:
    """Non-learned baselines, full filtered ranking over all nodes, both head and tail queries
    (same scorers as solve_suppKG/scripts/step1_tags_baselines.py; type = node's semtype set)."""
    allr = train + valid + test
    ents = first_appearance_order([train, valid, test]); eid = {e: i for i, e in enumerate(ents)}
    N = len(ents)
    deg = collections.Counter(x for h, _, t in train for x in (h, t))
    dvec = np.array([deg.get(e, 0) for e in ents], float)
    types = sorted(set(node_type[e] for e in ents)); tid = np.array([types.index(node_type[e]) for e in ents])
    rels = sorted({r for _, r, _ in allr})
    pop = {(r, s): np.zeros(N) for r in rels for s in ("h", "t")}
    tcount = {(r, s): np.zeros(len(types)) for r in rels for s in ("h", "t")}
    rev = collections.defaultdict(list)
    for h, r, t in train:
        pop[(r, "t")][eid[t]] += 1; pop[(r, "h")][eid[h]] += 1
        tcount[(r, "t")][tid[eid[t]]] += 1; tcount[(r, "h")][tid[eid[h]]] += 1
        rev[("t", r, t)].append(eid[h])   # tail query (t, r, ?) can copy answer h
        rev[("h", r, h)].append(eid[t])   # head query (?, r, h) can copy answer t
    tvec = {k: (v / max(v.sum(), 1))[tid] for k, v in tcount.items()}
    known = collections.defaultdict(set)
    for h, r, t in allr:
        known[("t", h, r)].add(eid[t]); known[("h", r, t)].add(eid[h])
    noise = np.random.default_rng(seed).random(N) * 1e-9
    s_deg = dvec + noise

    def rank(score, ans, filt):
        better = score > score[ans]
        f = [i for i in filt if i != ans]
        if f:
            better[f] = False
        return 1 + int(better.sum())

    names = ("degree", "type", "relpop", "rev_relpop")
    tags = tag(train, test)
    res = collections.defaultdict(lambda: collections.defaultdict(list))
    for (h, r, t), tg in zip(test, tags):
        for side in ("t", "h"):
            if side == "t":
                ans, filt, rc = eid[t], known[("t", h, r)], rev.get(("t", r, h), [])
            else:
                ans, filt, rc = eid[h], known[("h", r, t)], rev.get(("h", r, t), [])
            tv = tvec[(r, side)]
            s_type = tv + 1e-6 * dvec / (dvec.max() + 1) + noise
            s_rel = pop[(r, side)] + tv * 1e-3 + noise
            s_rev = s_rel.copy()
            if rc:
                s_rev[rc] += 1e9
            direction = "symmetric" if r in SYMMETRIC else "directed"
            for b, s in zip(names, (s_deg, s_type, s_rel, s_rev)):
                rk = rank(s, ans, filt)
                for g in ("all", tg, f"{tg}/{direction}"):
                    res[g][b].append(rk)
    table = {}
    for g, d in res.items():
        table[g] = {"queries": len(d["degree"])}
        for b in names:
            rk = np.array(d[b])
            table[g][b] = {"MRR": float(np.mean(1 / rk)), "H@10": float(np.mean(rk <= 10))}
    return table


def degree_hist(train) -> dict:
    deg = collections.Counter(x for h, _, t in train for x in (h, t))
    bins = [(1, 1), (2, 2), (3, 5), (6, 10), (11, 50), (51, 500), (501, 10 ** 9)]
    v = np.array(list(deg.values()))
    out = {f"{a}-{b}" if b < 10 ** 9 else f">{a - 1}": int(((v >= a) & (v <= b)).sum()) for a, b in bins}
    out.update(max=int(v.max()), median=float(np.median(v)), mean=float(v.mean()))
    return out


# --------------------------------------------------------------------------- I/O
def write_tsv(path: Path, rows) -> None:
    with open(path, "w") as f:
        for h, r, t in rows:
            f.write(f"{h}\t{r}\t{t}\n")


def write_index(d: Path, train, valid, test) -> None:
    ents = first_appearance_order([train, valid, test])
    rels = list(dict.fromkeys(r for rows in (train, valid, test) for _, r, _ in rows))
    e2i = {e: i for i, e in enumerate(ents)}
    r2i = {("head", r, "tail"): i for i, r in enumerate(rels)}
    for name, obj in (("entity2index", e2i), ("index2entity", {i: e for e, i in e2i.items()}),
                      ("relation2index", r2i), ("index2relation", {i: k for k, i in r2i.items()})):
        with open(d / f"{name}.pkl", "wb") as f:
            pickle.dump(obj, f, protocol=4)


def build(overwrite: bool = False) -> dict:
    out_dir = dataset_dir(DATASET)
    if out_dir.exists() and any(out_dir.iterdir()) and not overwrite:
        raise SystemExit(f"{out_dir} is not empty; pass --overwrite")
    out_dir.mkdir(parents=True, exist_ok=True)
    kg = json.load(open(SOURCE))
    node_type = {n["id"]: "|".join(n["semtypes"]) for n in kg["nodes"]}
    raw_rel = collections.Counter(l["key"] for l in kg["links"] if l["key"] in RELATIONS)
    self_loops = sum(l["source"] == l["target"] for l in kg["links"] if l["key"] in RELATIONS)
    tri = normalize(kg["links"])
    del kg
    train, valid, test = split_by_pair(tri, seed=42)

    write_tsv(out_dir / "train.tsv", train); write_tsv(out_dir / "valid.tsv", valid); write_tsv(out_dir / "test.tsv", test)
    write_index(out_dir, train, valid, test)
    with open(out_dir / "fp_provenance.tsv", "w") as f:
        f.write("head\trelation\ttail\tsplit\tpmid\tconf\tsentence\n")
        for split, rows in (("train", train), ("valid", valid), ("test", test)):
            for h, r, t in rows:
                for pmid, conf, sent in tri[(h, r, t)]:
                    f.write(f"{h}\t{r}\t{t}\t{split}\t{pmid}\t{conf}\t{sent}\n")

    nodes = first_appearance_order([train, valid, test])
    rel_counts = {s: dict(collections.Counter(r for _, r, _ in rows)) for s, rows in
                  (("train", train), ("valid", valid), ("test", test))}
    stats = {
        "source": str(SOURCE.relative_to(RAW.parents[1])), "source_md5": md5_file(SOURCE),
        "relations": list(RELATIONS), "symmetric": sorted(SYMMETRIC), "seed": 42, "split": [0.8, 0.1, 0.1],
        "raw_links_15rel": dict(raw_rel), "self_loops_dropped": self_loops,
        "triples_after_merge": len(tri), "nodes": len(nodes),
        "pairs": len({frozenset((h, t)) for h, _, t in tri}),
        "split_triples": {"train": len(train), "valid": len(valid), "test": len(test)},
        "train_nodes": len({x for h, _, t in train for x in (h, t)}),
        "relation_counts": rel_counts,
        "leak": {"valid": leak_report(train, valid), "test": leak_report(train, test)},
        "train_degree": degree_hist(train),
        "evidence_per_triple": dict(sorted(collections.Counter(min(len(v), 10) for v in tri.values()).items())),
    }
    print("computing trivial baselines on test ...", flush=True)
    stats["baselines_test"] = trivial_baselines(train, valid, test, node_type)
    with open(out_dir / "fp_build_stats.json", "w") as f:
        json.dump(stats, f, indent=1)
    (out_dir / "README.md").write_text(readme(stats))
    return stats


def readme(s: dict) -> str:
    L = ["# suppkg_v1", "",
         "Built by `fuselinker_plus/embeddings/build_suppkg_v1.py` from the original SuppKG v1 "
         f"(`{s['source']}`, md5 `{s['source_md5']}`). The old `suppkg/` folder is untouched.", "",
         "- 15 predicates (same as local `suppkg/`); one node per UMLS CUI (no `_semtype` suffix).",
         f"- self-loops dropped: {s['self_loops_dropped']}; COEXISTS_WITH / INTERACTS_WITH kept as ONE triple per pair "
         "(CUIs sorted), no generated reverses.",
         f"- split 80/10/10 by unordered node pair, seed {s['seed']}: a pair's triples never cross splits.",
         "- valid/test triples whose node never appears in train are KEPT (subset `unseen`, reported separately).",
         "- `fp_provenance.tsv`: one row per SemRep mention (PMID, confidence, sentence).", "",
         "| | train | valid | test |", "|---|---|---|---|",
         f"| triples | {s['split_triples']['train']} | {s['split_triples']['valid']} | {s['split_triples']['test']} |",
         f"| triples with a node unseen in train | – | {s['leak']['valid']['unseen_node_triples']} | {s['leak']['test']['unseen_node_triples']} |",
         f"| nodes unseen in train | – | {s['leak']['valid']['unseen_nodes']} | {s['leak']['test']['unseen_nodes']} |",
         "", f"Nodes: {s['nodes']} (train {s['train_nodes']}); node pairs: {s['pairs']}; "
         f"triples: {s['triples_after_merge']}.", "",
         "Leak vs train (must be 0): " + ", ".join(
             f"{sp} exact/reverse/same_pair = {s['leak'][sp]['exact']}/{s['leak'][sp]['reverse']}/{s['leak'][sp]['same_pair']}"
             for sp in ("valid", "test")), ""]
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--overwrite", action="store_true")
    s = build(ap.parse_args().overwrite)
    print(json.dumps({k: v for k, v in s.items() if k != "baselines_test"}, indent=1))
    for g in ("all", "clean", "unseen", "clean/directed", "clean/symmetric", "unseen/directed", "unseen/symmetric"):
        if g in s["baselines_test"]:
            d = s["baselines_test"][g]
            print(f"{g:18s} q={d['queries']:6d} " + "  ".join(
                f"{b} {d[b]['MRR']:.3f}/{d[b]['H@10']:.3f}" for b in ("degree", "type", "relpop", "rev_relpop")))


if __name__ == "__main__":
    main()
