"""CS8 unlearned baselines on the Hetionet TRAIN graph (all relations, undirected, unweighted):
  AA     : Adamic-Adar, sum over common neighbours 1/log(deg)
  PPR-rw : personalised PageRank, P = D^-1 A, alpha = 0.15, K = 20 (as in the paper)
Same candidate set as score.py (diseases for a drug / compounds for a disease, train CtD removed).
Writes out/pred_base_<method>.jsonl with the top-10 per query.
"""
import os, sys, json, pickle
import numpy as np, scipy.sparse as sp
sys.path.insert(0, "/home/anhlq/Documents/2026-ltt")
from fuselinker_plus import data as fdata

OUT = "/home/anhlq/Documents/2026-ltt/case-study/repurpose_cs8/out"
kg = fdata.load_kg("hetionet_aligned"); d = kg.data_dir
nm = json.load(open(os.path.join(d, "fp_names_rich.json")))
e2i = pickle.load(open(os.path.join(d, "entity2index.pkl"), "rb")); i2e = {v: k for k, v in e2i.items()}
r2i = pickle.load(open(os.path.join(d, "relation2index.pkl"), "rb")); CtD = r2i[("head", "CtD", "tail")]
N = kg.num_nodes; tr = np.asarray(kg.train_data)
types = np.array([nm[i2e[i]]["type"] for i in range(N)])
tr_ctd = set(map(tuple, tr[tr[:, 1] == CtD][:, [0, 2]].tolist()))
A = sp.coo_matrix((np.ones(2 * len(tr)), (np.r_[tr[:, 0], tr[:, 2]], np.r_[tr[:, 2], tr[:, 0]])), shape=(N, N)).tocsr()
A.data[:] = 1.0; A.eliminate_zeros()
deg = np.asarray(A.sum(1)).ravel()
W = sp.diags(1.0 / np.log(np.maximum(deg, 2)))
P = sp.diags(1.0 / np.maximum(deg, 1)) @ A

def aa(q): return np.asarray((A[q] @ W @ A).todense()).ravel()
def ppr(q, a=0.15, K=20):
    e = np.zeros(N); e[q] = 1; x = e.copy()
    for _ in range(K): x = (1 - a) * (P.T @ x) + a * e
    return x

QUERIES = [("drug", "Compound::DB00398"), ("drug", "Compound::DB00331"), ("drug", "Compound::DB01041"), ("drug", "Compound::DB00203"),
           ("drug", "Compound::DB00619"), ("drug", "Compound::DB00877"), ("drug", "Compound::DB00313"), ("drug", "Compound::DB01076"),
           ("disease", "Disease::DOID:10652"), ("disease", "Disease::DOID:2377")]
for meth, f in [("AA", aa), ("PPR-rw", ppr)]:
    rows = []
    for mode, ent in QUERIES:
        q = e2i[ent]; s = f(q)
        cand = np.where(types == ("Disease" if mode == "drug" else "Compound"))[0]
        pair = (lambda x: (q, int(x))) if mode == "drug" else (lambda x: (int(x), q))
        cand = np.array([x for x in cand if pair(x) not in tr_ctd])
        order = cand[np.lexsort((cand, -s[cand]))][:10]
        for k, x in enumerate(order, 1):
            rows.append({"query": nm[ent]["name"], "mode": mode, "rank": k, "candidate": nm[i2e[x]]["name"], "method": meth, "score": float(s[x])})
        print(meth, nm[ent]["name"], [nm[i2e[x]]["name"] for x in order])
    open(f"{OUT}/pred_base_{meth}.jsonl", "w").write("".join(json.dumps(r) + "\n" for r in rows))
