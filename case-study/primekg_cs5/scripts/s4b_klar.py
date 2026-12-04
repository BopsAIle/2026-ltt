"""S4b: KLaR+NN baseline. The new disease borrows the KLaR representation of its most name-similar seen PrimeKG disease
(cosine of fp_name_rich PubMedBERT vectors; T1 or T2 chosen on DEV), then KLaR scores every gene as head of disease_protein.
Out: ranks/bl_klarnn.npz"""
import sys

import numpy as np
import torch

sys.path.insert(0, __file__.rsplit("/", 1)[0])
sys.path.insert(0, "/home/anhlq/Documents/2026-ltt/case-study/primekg/scripts")
from common5 import *
import cs1_common as C1

kg = C1.get_kg()
N = kg.num_nodes
e2i = {e: i for i, e in enumerate(kg.ent)}
Q = load_queries()
genes = np.array([i for i, t in enumerate(kg.types) if t == "Gene"])
gpos = {g: j for j, g in enumerate(genes)}
isdev = np.array([r["split"] == "dev" for r in Q])
REL = kg.rel_names.index("disease_protein")
nm = np.load(f"{FLD}/fp_name_rich_pubmedbert_768.npy", mmap_mode="r")
seen_dis = np.array([i for i in range(N) if kg.types[i] == "Disease" and kg.seen[i]])
Dn = np.asarray(nm[seen_dis], np.float32)
Dn /= np.linalg.norm(Dn, axis=1, keepdims=True)

k = C1.KLaR("pubmedbert")
f = k.score_fn()
best = None
for text in ("T1", "T2"):
    E = np.load(f"{EMB}/new_name_{text}.npy")
    nn = seen_dis[np.argmax(E @ Dn.T, 1)]
    with torch.no_grad():
        S = f(torch.as_tensor(nn, device=C1.DEV), torch.full((len(nn),), REL, device=C1.DEV), 0)[:, torch.as_tensor(genes, device=C1.DEV)]
    S = S.float().cpu().numpy()
    rk = []
    for qi, r in enumerate(Q):
        A = [gpos[e2i[a]] for a in r["ans"]]
        for a in A:
            oth = np.zeros(len(genes), bool)
            oth[[b for b in A if b != a]] = True
            s = S[qi]
            rk.append((qi, a, 1 + ((s > s[a]) & ~oth).sum() + 0.5 * (((s == s[a]) & ~oth).sum() - 1)))
    m = np.mean([1 / x[2] for x in rk if isdev[x[0]]])
    print(f"KLaR+NN {text}: DEV MRR {m:.4f}; NN examples: " + "; ".join(f"{Q[i]['name']} -> {kg.names[nn[i]]}" for i in range(3)), flush=True)
    if best is None or m > best[0]:
        best = (m, text, S, rk, nn)
m, text, S, rk, nn = best
np.savez_compressed(f"{RANKS}/bl_klarnn.npz", scores=S, genes=genes, q=np.array([x[0] for x in rk]), ans=genes[np.array([x[1] for x in rk])],
                    rank=np.array([x[2] for x in rk]), config=json.dumps({"text": text}), nn=nn)
with open(f"{OUT}/s4_dev_grid.md", "a") as fo:
    fo.write(f"- **klarnn**: `{{\"text\": \"{text}\"}}` DEV MRR {m:.4f}\n")
print("=> klarnn", text, m)
