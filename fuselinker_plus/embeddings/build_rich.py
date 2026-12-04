"""Build every rich embedding file of a dataset (plan/quy_trinh_tao_embedding_text_va_graph_chuan_nhat.md).

  1. fp_names_rich.json            Bên 1 profiles (names_rich)
  2. fp_folds.tsv                  3 folds of train by unordered node pair (seed 42)
  3. fp_texts_rich_<v>.jsonl       Bên 2 segments for v in full, fold0..2 (verbalize_rich on train / train \\ fold_k)
  4. per encoder (max_len 256, cache <slug>_<dim>_len256):
       fp_name_rich_<slug>_<dim>.npy, fp_graphtext_rich_<slug>_<dim>_<v>.npy
  5. fp_graphfeat_rich_<v>.npy     numeric features (z-score with full statistics)
  6. fp_manifest_rich.json         inputs/outputs md5, model revisions, max_len, truncation counts

Usage (from /home/anhlq/Documents/2026-ltt):
  python -m fuselinker_plus.embeddings.build_rich --data kegg50k [--encoders pubmedbert bert flant5]
"""
from __future__ import annotations

import argparse
import datetime
import json
import time
from pathlib import Path

import numpy as np

from . import encode as E
from .common import RAW, dataset_dir, md5_file, node_order, read_split, split_path, write_json
from .features import graph_features, zscore
from .folds import N_FOLDS, SEED, assign_folds, versions, write_folds
from .names_rich import build_rich as build_names
from .relation_phrases import load_phrases
from .verbalize_rich import K, as_pool_segments, verbalize_rich, write_jsonl

MAX_LEN = 256
RAW_INPUTS = {
    "kegg50k": ["kegg/drug.tsv", "kegg/disease.tsv", "kegg/network.tsv", "kegg/pathway_hsa.tsv", "kegg/pathway_map.tsv",
                "kegg/flat/disease.txt", "kegg/brite/br08403.keg", "ncbi/Homo_sapiens.gene_info.gz",
                "ncbi/gene_history.gz", "hgnc/hgnc_complete_set.txt", "uniprot/uniprot_human_reviewed.tsv"],
    "hetionet_aligned": ["hetionet/hetionet-v1.0-nodes.tsv", "disease_ontology/doid.obo", "ncbi/Homo_sapiens.gene_info.gz",
                         "ncbi/gene_history.gz", "hgnc/hgnc_complete_set.txt", "uniprot/uniprot_human_reviewed.tsv"],
    "suppkg_v1": ["suppkg_v1/supp_kg.json", "adint/cui2name.json", "ncit/Thesaurus.OWL.zip", "umls_semtypes/2023AA/SRDEF"],
    "primekg": ["primekg/kg.csv", "primekg/nodes.tab", "primekg/drug_features.tab", "primekg/disease_features.tab",
                "ncbi/Homo_sapiens.gene_info.gz", "ncbi/gene_history.gz", "hgnc/hgnc_complete_set.txt",
                "uniprot/uniprot_human_reviewed.tsv"],
}
CODE = ["names_rich.py", "verbalize_rich.py", "build_rich.py", "encode.py", "features.py", "folds.py", "relation_phrases.yaml"]


def cache_dir(slug: str) -> Path:
    return E.CACHE_ROOT / f"{slug}_{E.ENCODERS[slug]['dim']}_len{MAX_LEN}"


def name_file(slug: str) -> str:
    return f"fp_name_rich_{slug}_{E.ENCODERS[slug]['dim']}.npy"


def graphtext_file(slug: str, v: str) -> str:
    return f"fp_graphtext_rich_{slug}_{E.ENCODERS[slug]['dim']}_{v}.npy"


def model_revision(model: str) -> str:
    ref = Path.home() / ".cache/huggingface/hub" / ("models--" + model.replace("/", "--")) / "refs" / "main"
    return ref.read_text().strip() if ref.exists() else "unknown"


def count_truncated(slug: str, strings: list[str], max_len: int = MAX_LEN) -> int:
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(E.ENCODERS[slug]["model"], local_files_only=True)
    n = 0
    for s in range(0, len(strings), 4096):
        n += sum(len(x) > max_len for x in tok(strings[s:s + 4096], add_special_tokens=True)["input_ids"])
    return n


class LazyEncoder:
    def __init__(self, slug: str):
        self.slug, self.enc = slug, None

    def __call__(self, strings):
        if self.enc is None:
            self.enc = E.Encoder(self.slug, max_len=MAX_LEN)
        t = time.time()
        v = self.enc(strings)
        print(f"    [{self.slug}] encoded {len(strings)} new strings in {time.time() - t:.1f}s", flush=True)
        return v


def encode_tables(slug: str, d: Path, order, names, texts) -> dict:
    cache, enc = E.VectorCache(cache_dir(slug), E.ENCODERS[slug]["dim"]), LazyEncoder(slug)
    n0 = len(cache.keys)
    profiles = [names[n]["profile"] for n in order]
    T = cache.get(profiles, enc)
    T /= np.linalg.norm(T, axis=1, keepdims=True)
    np.save(d / name_file(slug), T.astype(np.float32))
    segs = sorted({s["text"] for tx in texts.values() for n in order for s in tx[n]})
    print(f"  [{slug}] {len(profiles)} profiles, {len(segs)} unique segments", flush=True)
    V = cache.get(segs, enc)
    row = {s: i for i, s in enumerate(segs)}
    cache.save()
    files = {"name": name_file(slug)}
    for v, tx in texts.items():
        G = np.stack([E.pool(as_pool_segments(tx[n]), lambda s: V[row[s]]) for n in order])
        np.save(d / graphtext_file(slug, v), G)
        files[v] = graphtext_file(slug, v)
    cfg = E.ENCODERS[slug]
    return {"model": cfg["model"], "revision": model_revision(cfg["model"]), "arch": cfg["arch"],
            "pooling": "masked mean over the last hidden layer, L2", "dtype": f"{cfg['dtype']} inference",
            "max_len": MAX_LEN, "cache": str(cache_dir(slug)), "new_strings_encoded": len(cache.keys) - n0,
            "truncated_strings": {"profiles": count_truncated(slug, profiles), "segments": count_truncated(slug, segs)},
            "files": files}


def run(dataset: str, encoders=("pubmedbert", "bert", "flant5")) -> dict:
    t0 = time.time()
    d = dataset_dir(dataset)
    order = node_order(dataset)
    print(f"[{dataset}] {len(order)} nodes", flush=True)

    names = build_names(dataset, order)
    write_json(d / "fp_names_rich.json", names)
    print(f"[{dataset}] fp_names_rich.json ({sum(v['no_name'] for v in names.values())} unnamed)", flush=True)

    phrases = load_phrases()[dataset]
    train = read_split(dataset, "train")
    folds = assign_folds(train, N_FOLDS, SEED)
    write_folds(d / "fp_folds.tsv", train, folds)
    vers = versions(train, folds, N_FOLDS)
    texts = {}
    for v, e in vers.items():
        texts[v] = verbalize_rich(e, order, names, phrases, K)
        write_jsonl(d / f"fp_texts_rich_{v}.jsonl", order, texts[v])
    print(f"[{dataset}] texts: " + ", ".join(f"{v}={len(e)} edges" for v, e in vers.items()), flush=True)

    enc = {}
    for slug in encoders:
        enc[slug] = encode_tables(slug, d, order, names, texts)

    raw = {}
    for v, e in vers.items():
        raw[v], cols = graph_features(e, order, phrases, names)
    feats = zscore(raw, cols)
    for v in vers:
        np.save(d / f"fp_graphfeat_rich_{v}.npy", feats[v])

    outputs = (["fp_names_rich.json", "fp_folds.tsv"] + [f"fp_texts_rich_{v}.jsonl" for v in vers]
               + [f for e_ in enc.values() for f in e_["files"].values()] + [f"fp_graphfeat_rich_{v}.npy" for v in vers])
    here = Path(__file__).parent
    manifest = {
        "dataset": dataset, "spec": "plan/quy_trinh_tao_embedding_text_va_graph_chuan_nhat.md",
        "created": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "elapsed_seconds": round(time.time() - t0, 1), "node_count": len(order), "train_edges": len(train),
        "folds": {"n": N_FOLDS, "seed": SEED, "edges": {v: len(e) for v, e in vers.items()}},
        "encoders": enc,
        "features": {"columns": cols, "count": len(cols)},
        "inputs_md5": {**{f"raw/{p}": md5_file(RAW / p) for p in RAW_INPUTS[dataset]},
                       **{s: md5_file(split_path(dataset, s)) for s in ("train", "valid", "test")}},
        "code_md5": {c: md5_file(here / c) for c in CODE},
        "md5": {f: md5_file(d / f) for f in outputs},
    }
    write_json(d / "fp_manifest_rich.json", manifest)
    print(f"[{dataset}] done in {time.time() - t0:.0f}s", flush=True)
    return manifest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, choices=["kegg50k", "hetionet_aligned", "suppkg_v1", "primekg"])
    ap.add_argument("--encoders", nargs="+", default=["pubmedbert", "bert", "flant5"], choices=list(E.ENCODERS))
    a = ap.parse_args()
    run(a.data, tuple(a.encoders))


if __name__ == "__main__":
    main()
