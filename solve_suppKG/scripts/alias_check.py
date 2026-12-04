"""Are sibling nodes (same CUI, different semtype) different in the embedding files?
Also: neighbour overlap of siblings, and a 'sibling copy' baseline on alias-tagged test edges."""
import pickle
import sys
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

D = sys.argv[1]
e2i = pickle.load(open(f"{D}/entity2index.pkl", "rb"))
cui = lambda x: x.rsplit("_", 1)[0]
files = ["poincare_embeddings.npy", "pubmedbert_pretrained_embeddings_768.npy", "bert_pretrained_embeddings_768.npy",
         "flant5_pretrained_embeddings_768.npy", "llama2_pretrained_embeddings_4096.npy", "medllama_pretrained_embeddings_4096.npy"]
E = {f.split("_")[0]: np.load(f"{D}/{f}", mmap_mode="r") for f in files}


def cos(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


print("== Examples")
for c in ["C0025242", "C0025598", "C0527316", "C0004057"]:
    nodes = sorted(k for k in e2i if cui(k) == c)
    a, b = nodes[0], nodes[1]
    row = " | ".join(f"{k}: cos {cos(v[e2i[a]], v[e2i[b]]):.4f} identical={np.array_equal(v[e2i[a]], v[e2i[b]])}"
                     for k, v in E.items())
    print(f"  {a} vs {b}: {row}")

print("\n== All sibling pairs vs random pairs (mean cosine, % byte-identical)")
groups = defaultdict(list)
for k in e2i:
    groups[cui(k)].append(k)
pairs = [(g[i], g[j]) for g in groups.values() if len(g) > 1 for i in range(len(g)) for j in range(i + 1, len(g))]
rng = np.random.default_rng(0)
keys = list(e2i)
rand = [(keys[i], keys[j]) for i, j in rng.integers(0, len(keys), (len(pairs), 2)) if i != j]
for k, v in E.items():
    sp = [cos(v[e2i[a]], v[e2i[b]]) for a, b in pairs]
    ident = np.mean([np.array_equal(v[e2i[a]], v[e2i[b]]) for a, b in pairs])
    rp = [cos(v[e2i[a]], v[e2i[b]]) for a, b in rand[:5000]]
    # nearest-neighbour test: is the sibling the closest node overall? (sample 300 pairs)
    print(f"  {k:10s} siblings cos {np.mean(sp):.3f} (identical {ident:.1%})   random cos {np.mean(rp):.3f}")

print("\n== Graph structure: neighbour overlap (train) of siblings vs random degree-matched pairs")
rd = lambda f: pd.read_csv(f"{D}/{f}.tsv", sep="\t", header=None, names=["h", "r", "t"], dtype=str)
tr, te = rd("train"), rd("test")
nb = defaultdict(set)
for h, t in tr[["h", "t"]].itertuples(index=False):
    nb[h].add(cui(t)); nb[t].add(cui(h))
jac = lambda a, b: len(nb[a] & nb[b]) / max(1, len(nb[a] | nb[b]))
sp = [(a, b) for a, b in pairs if nb[a] and nb[b]]
print(f"  sibling pairs with edges on both sides: {len(sp)}; mean Jaccard(neighbour CUIs) {np.mean([jac(a, b) for a, b in sp]):.3f}; "
      f"share with >=1 common neighbour {np.mean([len(nb[a] & nb[b]) > 0 for a, b in sp]):.1%}")
deg = {k: len(v) for k, v in nb.items()}
bydeg = defaultdict(list)
for k, d in deg.items():
    bydeg[min(d, 50)].append(k)
rj, rc = [], []
for a, b in sp:
    a2 = rng.choice(bydeg[min(deg[a], 50)]); b2 = rng.choice(bydeg[min(deg[b], 50)])
    if a2 != b2:
        rj.append(jac(a2, b2)); rc.append(len(nb[a2] & nb[b2]) > 0)
print(f"  degree-matched random pairs: mean Jaccard {np.mean(rj):.3f}; share with >=1 common neighbour {np.mean(rc):.1%}")

print("\n== Alias-tagged test edges: how many have the SAME relation via sibling in train?")
tags = pd.read_csv(sys.argv[2], sep="\t")
al = tags[tags.tag == "alias"]
trT = set(map(tuple, tr[["h", "r", "t"]].values))
sibs = lambda x: [s for s in groups[cui(x)] if s != x] + [x]
same_rel = 0
for h, r, t in al[["h", "r", "t"]].itertuples(index=False):
    if any((h2, r, t2) in trT or (t2, r, h2) in trT for h2 in sibs(h) for t2 in sibs(t)):
        same_rel += 1
print(f"  alias edges {len(al)}; same relation via sibling in train {same_rel} ({same_rel / len(al):.1%})")
