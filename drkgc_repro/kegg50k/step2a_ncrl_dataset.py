"""Write Kegg50k in NCRL's dataset format (drkgc_repro/ncrl/datasets/kegg50k).

Rule mining uses the Kegg50k TRAIN triples only (the lightweight models are trained on the
train split; paper App. A.5). NCRL reads facts.txt.inv (facts + inverse 'inv_' facts, same
interleaved layout as NCRL's own wn-18rr/facts.txt.inv); everything is put in facts because
NCRL only adds inverses to facts. train/valid are empty so no valid/test triple leaks into the
rules; test.txt is required by the loader but unused for rule generation.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "FuseLinker2026/fuselinker/kegg50k"
DST = ROOT / "drkgc_repro/ncrl/datasets/kegg50k"
DST.mkdir(parents=True, exist_ok=True)


def read(p):
    return [l.rstrip("\n").split("\t") for l in open(p) if l.strip()]


train, valid, test = (read(SRC / f"{s}.txt") for s in ("train", "valid", "test"))
ents, rels = [], []
for h, r, t in train + valid + test:
    for e in (h, t):
        ents.append(e)
    rels.append(r)
ents = list(dict.fromkeys(ents))
rels = list(dict.fromkeys(rels))
assert all("-" not in r and "|" not in r and "inv_" not in r for r in rels)

(DST / "entities.txt").write_text("\n".join(ents) + "\n")
(DST / "relations.txt").write_text("\n".join(rels) + "\n")
(DST / "facts.txt").write_text("".join(f"{h}\t{r}\t{t}\n" for h, r, t in train))
(DST / "facts.txt.inv").write_text("".join(f"{h}\t{r}\t{t}\n{t}\tinv_{r}\t{h}\n" for h, r, t in train))
(DST / "train.txt").write_text("")
(DST / "valid.txt").write_text("")
(DST / "test.txt").write_text("".join(f"{h}\t{r}\t{t}\n" for h, r, t in test))
print(len(ents), "entities", len(rels), "relations", len(train), "facts")
