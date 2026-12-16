"""Build the inputs of DrKGC's prompt_subgraph.py for Kegg50k.

Writes to drkgc_repro/data/kegg50k:
  train.tsv / valid.tsv / test.tsv        raw KG splits (KEGG ids), = Kegg50k .txt files
  entity2id.pkl (KEGG id -> id), id2entity.pkl (id -> display name), id2relation.pkl (id -> name)
      ids are the ComplEx / fuselinker `Data` ids, so rows of entity_embeddings.pt match.
  lexicon_tail_prediction.json / lexicon_head_prediction.json   (question-template lexicon)
  train_cand.json / valid_cand.json / test_cand.json   coarse-ranking records with names

Valid re-partition (paper App. A.5, as in the authors' released WN18RR/FB15k-237 JSONs):
the 6,000 valid queries (tail + head of 3,000 triples) are shuffled (seed 3407) and split by
query 90/10; the 90% part becomes the LLM training set keeping only queries whose gold answer
is in the top-20 candidates; the 10% part (600 queries, all kept) is the held-out set used for
early stopping / grid selection. Test = every test triple in both directions.

Display names: fp_names.json 'name' (KEGG REST / NCBI). Names shared by several nodes (104 groups,
249 nodes incl. 47 unnamed nodes) get the KEGG id appended, e.g. 'Tuberculosis (H00342)', so that
the generated answer string maps to exactly one entity.
"""
import json
import pickle
import random
import shutil
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from fuselinker_plus.data import load_kg  # noqa: E402

SRC = ROOT / "FuseLinker2026/fuselinker/kegg50k"
OUT = ROOT / "drkgc_repro/data/kegg50k"
LEX = ROOT / "drkgc_repro/kegg50k/lexicon"
SEED, K, HELD_OUT_FRAC = 3407, 20, 0.10

kg = load_kg("kegg50k")
d = kg.kg
e2i = dict(d.entity2index)
r2i = {(k[1] if isinstance(k, tuple) else k): v for k, v in d.relation2index.items()}
i2r = {v: k for k, v in r2i.items()}
for split, arr in (("train", kg.train_data), ("valid", kg.valid_data), ("test", kg.test_data)):
    rows = [l.rstrip("\n").split("\t") for l in open(SRC / f"{split}.txt") if l.strip()]
    ids = np.array([[e2i[h], r2i[r], e2i[t]] for h, r, t in rows])
    assert (ids == arr).all(), split
    shutil.copy(SRC / f"{split}.txt", OUT / f"{split}.tsv")

names = json.load(open(SRC / "fp_names.json"))
raw = {k: v["name"] for k, v in names.items()}
cnt = Counter(raw.values())
disp = {k: (f"{n} ({k})" if cnt[n] > 1 else n) for k, n in raw.items()}
assert len(set(disp.values())) == len(disp)
i2e_id = {v: k for k, v in e2i.items()}
id2entity = {i: disp[i2e_id[i]] for i in range(kg.num_nodes)}
pickle.dump(e2i, open(OUT / "entity2id.pkl", "wb"))
pickle.dump(id2entity, open(OUT / "id2entity.pkl", "wb"))
pickle.dump(i2r, open(OUT / "id2relation.pkl", "wb"))
for f in ("lexicon_tail_prediction.json", "lexicon_head_prediction.json"):
    lex = json.load(open(LEX / f))
    assert set(lex) == set(r2i), f
    shutil.copy(LEX / f, OUT / f)


def named(rec):
    h, r, t = rec["triple_id"]
    rec = dict(rec)
    out = {
        "triple": [id2entity[h], i2r[r], id2entity[t]],
        "triple_id": [h, r, t],
        "type": rec["type"],
        "query_entity": id2entity[rec["query_entity_id"]],
        "query_entity_id": rec["query_entity_id"],
        "rank_entities": [id2entity[e] for e in rec["rank_entities_id"]],
        "rank_entities_id": rec["rank_entities_id"],
        "rank": rec["rank"],
    }
    return out


valid = [named(r) for r in json.load(open(OUT / "candidates_valid.json"))]
test = [named(r) for r in json.load(open(OUT / "candidates_test.json"))]
idx = list(range(len(valid)))
random.Random(SEED).shuffle(idx)
n_held = int(round(HELD_OUT_FRAC * len(valid)))
held = [valid[i] for i in idx[:n_held]]
train_all = [valid[i] for i in idx[n_held:]]
train = [r for r in train_all if r["rank"] <= K]
for name, data in (("train_cand", train), ("valid_cand", held), ("test_cand", test)):
    json.dump(data, open(OUT / f"{name}.json", "w"), ensure_ascii=False)
stats = {
    "valid_queries": len(valid), "held_out_valid": len(held), "train_pool": len(train_all),
    "train_gold_in_top20": len(train), "test_queries": len(test),
    "held_gold_in_top20": float(np.mean([r["rank"] <= K for r in held])),
    "test_gold_in_top20": float(np.mean([r["rank"] <= K for r in test])),
    "duplicate_name_nodes_disambiguated": sum(c for c in cnt.values() if c > 1),
}
json.dump(stats, open(OUT / "split_stats.json", "w"), indent=1)
print(json.dumps(stats, indent=1))
