"""Case study #3 retrain (2026-12-04): rich PubMedBERT embeddings for kegg50k_all.

kegg50k_all = old Kegg50k with train := train + valid + test (63,080 triples). Node profiles
(fp_name_rich, fp_names_rich.json) do not depend on edges -> copied from kegg50k. Graph-text
(full + 3 OOF folds), fp_folds.tsv and fp_graphfeat_rich_* are rebuilt from the full edge set,
with exactly the same code as fuselinker_plus/embeddings/build_rich.py.
The original kegg50k directory is never written.

Run (vllm python, from /home/anhlq/Documents/2026-ltt):
  python -m case-study... (not a package) ->
  PYTHONPATH=. python case-study/kegg50k/scripts/build_all_embeddings.py
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path("/home/anhlq/Documents/2026-ltt")
sys.path.insert(0, str(ROOT))
from fuselinker_plus.embeddings import build_rich as B  # noqa: E402
from fuselinker_plus.embeddings.common import first_appearance_order, md5_file, write_json  # noqa: E402
from fuselinker_plus.embeddings.features import graph_features, zscore  # noqa: E402
from fuselinker_plus.embeddings.folds import N_FOLDS, SEED, assign_folds, versions, write_folds  # noqa: E402
from fuselinker_plus.embeddings.relation_phrases import load_phrases  # noqa: E402
from fuselinker_plus.embeddings.verbalize_rich import K, verbalize_rich, write_jsonl  # noqa: E402

D = ROOT / "case-study/kegg50k/data_all/kegg50k_all"
OLD = ROOT / "FuseLinker2026/fuselinker/kegg50k"


def read(p):
    return [tuple(l.rstrip("\n").split("\t")) for l in open(p) if l.strip()]


t0 = time.time()
train, valid, test = (read(D / f"{s}.txt") for s in ("train", "valid", "test"))
order = first_appearance_order([train, valid, test])
old_order = first_appearance_order([read(OLD / f"{s}.txt") for s in ("train", "valid", "test")])
assert order == old_order, "node order changed"
names = json.load(open(D / "fp_names_rich.json"))
phrases = load_phrases()["kegg50k"]
folds = assign_folds(train, N_FOLDS, SEED)
write_folds(D / "fp_folds.tsv", train, folds)
vers = versions(train, folds, N_FOLDS)
texts = {}
for v, e in vers.items():
    texts[v] = verbalize_rich(e, order, names, phrases, K)
    write_jsonl(D / f"fp_texts_rich_{v}.jsonl", order, texts[v])
print("texts:", {v: len(e) for v, e in vers.items()}, flush=True)

enc = B.encode_tables("pubmedbert", D, order, names, texts)
old_name = np.load(OLD / "fp_name_rich_pubmedbert_768.npy")
assert np.allclose(np.load(D / "fp_name_rich_pubmedbert_768.npy"), old_name, atol=1e-6), "name table differs"

raw = {}
for v, e in vers.items():
    raw[v], cols = graph_features(e, order, phrases, names)
feats = zscore(raw, cols)
for v in vers:
    np.save(D / f"fp_graphfeat_rich_{v}.npy", feats[v])

outputs = (["fp_folds.tsv"] + [f"fp_texts_rich_{v}.jsonl" for v in vers] + list(enc["files"].values())
           + [f"fp_graphfeat_rich_{v}.npy" for v in vers])
write_json(D / "fp_manifest_rich.json", {
    "dataset": "kegg50k_all", "note": "train = kegg50k train+valid+test; valid/test = old copies (in train, not for eval)",
    "node_count": len(order), "train_edges": len(train),
    "folds": {"n": N_FOLDS, "seed": SEED, "edges": {v: len(e) for v, e in vers.items()}},
    "encoders": {"pubmedbert": enc}, "features": {"columns": cols, "count": len(cols)},
    "inputs_md5": {s: md5_file(D / f"{s}.txt") for s in ("train", "valid", "test")},
    "md5": {f: md5_file(D / f) for f in outputs},
})
print(f"done in {time.time() - t0:.0f}s", flush=True)
