"""Step 4: verbalised neighbourhood text ("graph-text") per node.

For every node: one segment per (relation, direction) group,
    "<node type>. <relation phrase>: n1, n2, n3, n4, n5."
listing at most K=5 neighbours, the ones with the HIGHEST degree (ties -> lower node index first).
The node's own name never appears; no edge counts are written. A node without edges gets exactly
one segment "<node type>. No known connections.". Each segment is returned with n_r = number of
distinct neighbours in its group (used later for the pooling weight log(1 + n_r)).

Only the edges passed in are used (train, or train minus fold k), so held-out edges cannot leak.

Usage:  python -m fuselinker_plus.embeddings.verbalize --data hetionet_aligned|kegg50k|suppkg_v1
"""
from __future__ import annotations

import argparse
import collections
import json
import random

import numpy as np

from .common import dataset_dir, node_order, read_split
from .relation_phrases import load_phrases

K = 5
NO_EDGES = "No known connections."
DEG_BINS = ((0, 0), (1, 1), (2, 2), (3, 5), (6, 10), (11, 50), (51, 500), (501, 10 ** 9))


def unique_edges(edges, phrases):
    """Deduplicate; symmetric relations are canonicalised so (a,r,b) == (b,r,a); self-loops dropped."""
    out = set()
    for h, r, t in edges:
        if h == t:
            continue
        p = phrases[r]                      # KeyError on an unknown relation (intended)
        if "sym" in p and t < h:
            h, t = t, h
        out.add((h, r, t))
    return out


def degrees(uedges) -> collections.Counter:
    deg = collections.Counter()
    for h, _, t in uedges:
        deg[h] += 1
        deg[t] += 1
    return deg


def neighbour_lists(edges, order, phrases, k: int = K, names: dict | None = None):
    """{node: [(relation, direction, top-k neighbour ids, n_r), ...]} and the degree Counter of the same graph.
    direction is "out" / "in" / "sym"; ranking = degree desc, then position in `order`.
    With `names`, neighbours whose name equals the node's own name (case-insensitive) are never listed
    (the next-ranked neighbour takes the slot; a group left empty is dropped). n_r = full group size."""
    ue = unique_edges(edges, phrases)
    deg = degrees(ue)
    idx = {n: i for i, n in enumerate(order)}
    groups: dict[str, dict[tuple[str, str], set]] = collections.defaultdict(lambda: collections.defaultdict(set))
    for h, r, t in ue:
        if "sym" in phrases[r]:
            groups[h][(r, "sym")].add(t)
            groups[t][(r, "sym")].add(h)
        else:
            groups[h][(r, "out")].add(t)
            groups[t][(r, "in")].add(h)
    key = (lambda n: names[n]["name"].strip().lower()) if names is not None else None
    lists = {}
    for n in order:
        segs = []
        for (r, d), nb in groups.get(n, {}).items():
            cand = sorted(nb, key=lambda x: (-deg[x], idx[x]))
            if key is not None:
                own = key(n)
                cand = [x for x in cand if key(x) != own]
            if cand:
                segs.append((r, d, cand[:k], len(nb)))
        lists[n] = segs
    return lists, deg


def render(lists, order, names, phrases) -> dict[str, list[tuple[str, int]]]:
    out = {}
    for n in order:
        typ = names[n]["type"]
        segs = [(f"{typ}. {phrases[r][d]}: {', '.join(names[x]['name'] for x in top)}.", n_r)
                for r, d, top, n_r in lists[n]]
        segs.sort(key=lambda s: (-s[1], s[0]))
        out[n] = segs or [(f"{typ}. {NO_EDGES}", 0)]
    return out


def verbalize(edges, order, names, phrases, k: int = K) -> dict[str, list[tuple[str, int]]]:
    """edges: iterable of (h, r, t) ids; order: node ids in row order; names: {id: {"name", "type"}};
    phrases: {relation: {"out", "in"} | {"sym"}}. Returns {id: [(segment, n_r), ...]} for every id in order."""
    lists, _ = neighbour_lists(edges, order, phrases, k, names)
    return render(lists, order, names, phrases)


# --------------------------------------------------------------------------- dataset level
def load_names(dataset: str) -> dict:
    with open(dataset_dir(dataset) / "fp_names.json") as f:
        return json.load(f)


def build_full(dataset: str):
    order = node_order(dataset)
    names = load_names(dataset)
    phrases = load_phrases()[dataset]
    train = read_split(dataset, "train")
    texts = verbalize(train, order, names, phrases)
    deg = degrees(unique_edges(train, phrases))
    return order, texts, deg, names


def write_jsonl(path, order, texts) -> None:
    with open(path, "w") as f:
        for i, n in enumerate(order):
            f.write(json.dumps({"index": i, "node": n, "segments": texts[n]}, ensure_ascii=False) + "\n")


def deg_bin(d: int) -> str:
    for a, b in DEG_BINS:
        if a <= d <= b:
            return f"{a}" if a == b else (f"{a}-{b}" if b < 10 ** 9 else f">{a - 1}")


def report(dataset: str, order, texts, deg, names, n_samples: int = 20, seed: int = 0, tokenizer=None) -> str:
    L = [f"## {dataset}: {len(order)} nodes"]
    train_nodes = set(deg)
    in_split = {x for s in ("valid", "test") for h, _, t in read_split(dataset, s) for x in (h, t)}
    no_conn = [n for n in order if texts[n][0][1] == 0]
    L.append(f"  'No known connections': {len(no_conn)} "
             f"(in train but no edge: {sum(n in train_nodes for n in no_conn)}, "
             f"only in valid/test: {sum(n not in train_nodes and n in in_split for n in no_conn)})")
    nseg = np.array([len(texts[n]) for n in order])
    L.append(f"  segments/node: mean {nseg.mean():.2f}  median {np.median(nseg):.0f}  max {nseg.max()}  "
             f"total {nseg.sum()}  unique {len({s for n in order for s, _ in texts[n]})}")
    dup = collections.Counter(tuple(s for s, _ in texts[n]) for n in order)
    L.append(f"  nodes sharing an identical text with another node: {sum(c for c in dup.values() if c > 1)}")
    if tokenizer is not None:
        uniq = sorted({s for n in order for s, _ in texts[n]})
        lens = np.array([len(x) for x in tokenizer(uniq, add_special_tokens=True)["input_ids"]])
        L.append(f"  tokens/segment (with [CLS]/[SEP], unique segments): mean {lens.mean():.1f}  "
                 f"p50 {np.median(lens):.0f}  p95 {np.percentile(lens, 95):.0f}  max {lens.max()}  "
                 f"> 128: {(lens > 128).sum()} ({(lens > 128).mean():.2%})")
    by_bin = collections.defaultdict(lambda: collections.defaultdict(list))   # bin -> type -> nodes
    for n in order:
        by_bin[deg_bin(deg.get(n, 0))][names[n]["type"]].append(n)
    bins = [deg_bin(a) for a, _ in DEG_BINS]
    L.append("  degree bins: " + ", ".join(f"{b}: {sum(map(len, by_bin[b].values()))}" for b in bins))
    # samples: round-robin over degree bins; inside a bin rotate over node types (most frequent first)
    rng = random.Random(seed)
    picks, turn = [], collections.Counter()
    while len(picks) < n_samples and any(any(by_bin[b].values()) for b in bins):
        for b in bins:
            types = sorted((t for t, v in by_bin[b].items() if v), key=lambda t: (-len(by_bin[b][t]), t))
            if types and len(picks) < n_samples:
                pool = by_bin[b][types[turn[b] % len(types)]]
                turn[b] += 1
                picks.append(pool.pop(rng.randrange(len(pool))))
    unseen = [n for n in order if n not in train_nodes]
    if unseen and not any(n in unseen for n in picks):
        picks[-1] = rng.choice(unseen)
    L.append(f"  {len(picks)} samples:")
    for n in sorted(picks, key=lambda x: deg.get(x, 0)):
        tag = "" if n in train_nodes else "  [only in valid/test]"
        L.append(f"  - {n}  deg={deg.get(n, 0)}  name={names[n]['name'][:70]!r}{tag}")
        for s, c in texts[n]:
            L.append(f"      [n_r={c}] {s}")
    return "\n".join(L)


def load_tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained("microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext",
                                         local_files_only=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, choices=["hetionet_aligned", "kegg50k", "suppkg_v1"])
    ap.add_argument("--samples", type=int, default=20)
    ap.add_argument("--no_write", action="store_true")
    ap.add_argument("--no_tokens", action="store_true")
    a = ap.parse_args()
    order, texts, deg, names = build_full(a.data)
    print(report(a.data, order, texts, deg, names, a.samples, tokenizer=None if a.no_tokens else load_tokenizer()))
    if not a.no_write:
        p = dataset_dir(a.data) / "fp_texts_full.jsonl"
        write_jsonl(p, order, texts)
        print("wrote", p)


if __name__ == "__main__":
    main()
