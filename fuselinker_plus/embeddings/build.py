"""Steps 5-7 for one dataset: folds -> graph-text (full + 3 folds) -> PubMedBERT encode (once, cached)
-> pooled tables -> numeric features -> manifest.

Usage:  HF_HUB_OFFLINE=1 python -m fuselinker_plus.embeddings.build --data <datasets...> [--encoders pubmedbert bert flant5]
Writes only new fp_* files into the dataset folder (requires fp_names.json from names.py).
"""
from __future__ import annotations

import argparse
import datetime
import json
import time
from pathlib import Path

import numpy as np

from . import encode as E
from .common import RAW, dataset_dir, md5_file, node_order, read_split
from .features import graph_features, zscore
from .folds import N_FOLDS, SEED, assign_folds, versions, write_folds
from .relation_phrases import PATH as PHRASES_PATH, load_phrases
from .verbalize import K, load_names, verbalize, write_jsonl


class LazyEncoder:
    def __init__(self, slug: str):
        self.slug, self.enc = slug, None

    def __call__(self, strings):
        if self.enc is None:
            self.enc = E.Encoder(self.slug)
        t = time.time()
        v = self.enc(strings)
        print(f"    [{self.slug}] encoded {len(strings)} new strings in {time.time() - t:.0f}s", flush=True)
        return v


def model_revision(model: str) -> str:
    ref = Path.home() / ".cache/huggingface/hub" / ("models--" + model.replace("/", "--")) / "refs" / "main"
    return ref.read_text().strip() if ref.exists() else "unknown"


def encode_tables(slug: str, d: Path, order, names, texts) -> tuple[dict, list[str]]:
    """Name table + one graph-text table per version for one encoder. Returns (manifest entry, files)."""
    cache = E.VectorCache(E.cache_dir(slug))
    enc = LazyEncoder(slug)
    n0 = len(cache.keys)
    name_tab = cache.get([names[n]["name"] for n in order], enc)
    name_tab /= np.linalg.norm(name_tab, axis=1, keepdims=True)
    np.save(d / E.name_file(slug), name_tab.astype(np.float32))
    segs = sorted({s for tx in texts.values() for n in order for s, _ in tx[n]})
    seg_vec = cache.get(segs, enc)
    row = {s: i for i, s in enumerate(segs)}
    cache.save()
    files = [E.name_file(slug)]
    for v, tx in texts.items():
        np.save(d / E.graphtext_file(slug, v), E.pool_all(tx, order, lambda s: seg_vec[row[s]]))
        files.append(E.graphtext_file(slug, v))
    cfg = E.ENCODERS[slug]
    entry = {"model": cfg["model"], "revision": model_revision(cfg["model"]), "arch": cfg["arch"],
             "pooling": "mean over attention mask (last hidden layer)", "dtype": f"{cfg['dtype']} inference, float32 output",
             "max_len": E.MAX_LEN, "batch": E.BATCH, "l2_normalised": True, "cache": str(E.cache_dir(slug)),
             "truncated_strings": enc.enc.n_truncated if enc.enc else "none encoded this run (cache hit)",
             "new_strings_encoded": len(cache.keys) - n0, "files": files}
    return entry, files


def run(dataset: str, encoders=("pubmedbert",)) -> dict:
    d = dataset_dir(dataset)
    t0 = time.time()
    order = node_order(dataset)
    names = load_names(dataset)
    assert set(names) == set(order), "fp_names.json does not cover the node order"
    phrases = load_phrases()[dataset]
    train = read_split(dataset, "train")

    folds = assign_folds(train, N_FOLDS, SEED)
    write_folds(d / "fp_folds.tsv", train, folds)
    vers = versions(train, folds, N_FOLDS)
    print(f"[{dataset}] folds: " + ", ".join(f"{k}={len(v)} edges" for k, v in vers.items()), flush=True)

    texts = {v: verbalize(e, order, names, phrases, K) for v, e in vers.items()}
    write_jsonl(d / "fp_texts_full.jsonl", order, texts["full"])
    n_segs = len({s for tx in texts.values() for n in order for s, _ in tx[n]})
    print(f"[{dataset}] unique segments over all versions: {n_segs}", flush=True)

    old = {}
    if (d / "fp_manifest.json").exists():
        old = json.load(open(d / "fp_manifest.json"))
    enc_entries = dict(old.get("encoders", {}))
    if "encoder" in old:                                  # manifest written before multi-encoder support
        enc_entries.setdefault("pubmedbert", {**old["encoder"], "files": [E.name_file("pubmedbert")] +
                                              [E.graphtext_file("pubmedbert", v) for v in vers]})
    for slug in encoders:
        enc_entries[slug], _ = encode_tables(slug, d, order, names, texts)

    raw_feats = {}
    for v, e in vers.items():
        t = time.time()
        raw_feats[v], cols = graph_features(e, order, phrases, names)
        print(f"[{dataset}] features {v}: {time.time() - t:.0f}s", flush=True)
    for v, X in zscore(raw_feats, cols, ref="full").items():
        np.save(d / f"fp_graphfeat_{v}.npy", X)

    outputs = ["fp_names.json", "fp_folds.tsv", "fp_texts_full.jsonl"] + [f"fp_graphfeat_{v}.npy" for v in vers] + \
              [f for e in enc_entries.values() for f in e["files"]]
    fold_sizes = {f"fold{k}": int(sum(f == k for f in folds)) for k in range(N_FOLDS)}
    manifest = {
        "dataset": dataset, "created": datetime.datetime.now().isoformat(timespec="seconds"),
        "code": "fuselinker_plus/embeddings (names, verbalize, encode, features, folds, build)",
        "inputs": {f: md5_file(d / f) for f in ("train.tsv" if (d / "train.tsv").exists() else "train.txt",
                                                  "valid.tsv" if (d / "valid.tsv").exists() else "valid.txt",
                                                  "test.tsv" if (d / "test.tsv").exists() else "test.txt")},
        "relation_phrases_md5": md5_file(PHRASES_PATH),
        "raw_sources_md5sums": str(RAW / "MD5SUMS"),
        "row_order": "first appearance over concat(train, valid, test), head before tail (= common/data_loader.py Data)",
        "nodes": len(order),
        "encoders": enc_entries,
        "graph_text": {"neighbours_per_group": K, "ranking": "degree desc, tie -> lower row index",
                       "degree": "unique incident triples of the version's graph (symmetric canonicalised)",
                       "pooling": "weighted mean of segment vectors, w = log(1 + n_r), then L2; "
                                  "single n_r = 0 segment -> its own vector",
                       "homonyms": "neighbours with the node's own name (case-insensitive) are not listed",
                       "unique_segments": n_segs},
        "features": {"columns": cols, "zscore_ref": "full", "flags_unscaled": True},
        "folds": {"k": N_FOLDS, "seed": SEED, "unit": "unordered node pair of train", "edges_per_fold": fold_sizes,
                  "version_k": "train minus fold k"},
        "outputs": {f: md5_file(d / f) for f in outputs},
        "seconds": round(time.time() - t0, 1),
    }
    with open(d / "fp_manifest.json", "w") as f:
        json.dump(manifest, f, indent=1)
    print(f"[{dataset}] done in {manifest['seconds']}s", flush=True)
    return manifest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, nargs="+", choices=["hetionet_aligned", "kegg50k", "suppkg_v1"])
    ap.add_argument("--encoders", nargs="+", default=["pubmedbert"], choices=sorted(E.ENCODERS))
    a = ap.parse_args()
    for ds in a.data:
        run(ds, a.encoders)


if __name__ == "__main__":
    main()
