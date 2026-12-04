"""Re-encode PrimeKG drug profiles with leak-prone fields removed (vllm env, CPU).
S1 = drop Indication + Mechanism of action (keep Description, Category)
S2 = drop Description + Indication + Mechanism + Category (name only: 'Drug: X.')
Applied to every UNSEEN drug node (train degree 0) that has any of these fields. Writes full [N,768] matrices.
"""
import sys, json, re, numpy as np, pickle
sys.path.insert(0, "/home/anhlq/Documents/2026-ltt")
from fuselinker_plus.embeddings.encode import Encoder
from fuselinker_plus.embeddings.names_rich import join_profile
D = "/home/anhlq/Documents/2026-ltt/FuseLinker2026/fuselinker/primekg"
names = json.load(open(f"{D}/fp_names_rich.json"))
i2e = pickle.load(open(f"{D}/index2entity.pkl", "rb"))
N = len(i2e); ents = [str(i2e[i]) for i in range(N)]
deg = np.zeros(N, int)
e2i = {e: i for i, e in enumerate(ents)}
for line in open(f"{D}/train.tsv"):
    p = line.rstrip("\n").split("\t")
    if len(p) < 3: continue
    for x in (p[0], p[2]):
        if x in e2i: deg[e2i[x]] += 1
NM = np.load(f"{D}/fp_name_rich_pubmedbert_768.npy")
tgt = [i for i in range(N) if deg[i] == 0 and names[ents[i]]["type"] == "Drug" and names[ents[i]]["fields"]]
print("unseen drugs with fields", len(tgt), "unseen total", (deg == 0).sum())
LAB = {"description": "Description", "indication": "Indication", "mechanism": "Mechanism of action", "category": "Category"}


def parse(prof):   # split 'Drug: X. Description: ... Indication: ...' back into fields
    keys = "|".join(LAB.values())
    parts = re.split(r"\.\s(?=(?:%s): )" % keys, prof.rstrip("."))
    out = {"head": parts[0]}
    for p in parts[1:]:
        k, v = p.split(": ", 1); out[k] = v
    return out


enc = Encoder("pubmedbert", max_len=256, batch=64, device="cpu")
orig = [names[ents[i]]["profile"] for i in tgt]
s1, s2 = [], []
for i, pr in zip(tgt, orig):
    f = parse(pr)
    s1.append(join_profile([f["head"]] + [f"{k}: {v}" for k, v in f.items() if k in ("Description", "Category")]))
    s2.append(join_profile([f["head"]]))
V0 = enc(orig); cos = (V0 * NM[tgt]).sum(1)
print("re-encode check cos min %.5f median %.5f" % (cos.min(), np.median(cos)))
print("example:\n ORIG", orig[0][:400], "\n S1", s1[0][:300], "\n S2", s2[0])
for tag, strs in (("S1", s1), ("S2", s2)):
    M = NM.copy(); M[tgt] = enc(strs).astype(NM.dtype); np.save(f"pk_name_{tag}.npy", M)
json.dump({"targets": tgt, "S1": s1, "S2": s2}, open("pk_strip_profiles.json", "w"))
