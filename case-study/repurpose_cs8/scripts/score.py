"""CS8: drug-repurposing case study on Hetionet with PrismLink (FL++ v2), FuseLinker-style tables.

Loads fuselinker_v2/runs/hetionet_aligned/pubmedbert_s42_cs8_ckpt/best.pt (same rebuild as kegg50k flv2.V2Scorer),
scores on the TRAIN graph only.
  drug mode   : (drug, CtD, ?)  -> rank all 136 Disease nodes
  disease mode: (?, CtD, disease) -> rank all 1524 Compound nodes
Candidates that are already CtD edges in TRAIN are removed (they were seen). Edges in valid/test are kept and flagged
('held-out'), edges in no split are 'novel'. CpD (palliates) edges in train are flagged too.
Usage: score.py drug  Compound::DB00331 [...]
       score.py disease Disease::DOID:10652 [...]
"""
import os, sys, json
from argparse import Namespace
import numpy as np, torch

ROOT = "/home/anhlq/Documents/2026-ltt"
sys.path.insert(0, ROOT)
from fuselinker_plus import data as fdata
from fuselinker_v2.model import FuseLinkerV2, CompactRelationGraphV2
from fuselinker_v2.structural import StructuralPairwiseEngine

CKPT = os.environ.get("CS8_CKPT", f"{ROOT}/fuselinker_v2/runs/hetionet_aligned/pubmedbert_s42_cs8_ckpt/best.pt")
OUT = f"{ROOT}/case-study/repurpose_cs8/out"
TOPK = int(os.environ.get("CS8_TOPK", 20))
dev = "cuda"

kg = fdata.load_kg("hetionet_aligned")
d = kg.data_dir
nm = json.load(open(os.path.join(d, "fp_names_rich.json")))
import pickle
e2i = pickle.load(open(os.path.join(d, "entity2index.pkl"), "rb"))
i2e = {v: k for k, v in e2i.items()}
r2i = pickle.load(open(os.path.join(d, "relation2index.pkl"), "rb"))
CtD = r2i[("head", "CtD", "tail")]; CpD = r2i[("head", "CpD", "tail")]
N, R = kg.num_nodes, kg.num_rels
types = np.array([nm[i2e[i]]["type"] for i in range(N)])

def edges(data, r):
    a = np.asarray(data); a = a[a[:, 1] == r]
    return set(map(tuple, a[:, [0, 2]].tolist()))
tr_ctd, va_ctd, te_ctd = edges(kg.train_data, CtD), edges(kg.valid_data, CtD), edges(kg.test_data, CtD)
tr_cpd = edges(kg.train_data, CpD) | edges(kg.valid_data, CpD) | edges(kg.test_data, CpD)

c = torch.load(CKPT, map_location="cpu", weights_only=False)
a = Namespace(**c["args"]); summ = c["summary"]
gt, _ = fdata.load_graphtext_embedding(d, N, encoder=a.encoder, version="full", embedding_tag=a.embedding_tag)
ne, _ = fdata.load_name_embedding(d, N, encoder=a.encoder, embedding_tag=a.embedding_tag)
cg = CompactRelationGraphV2(N, R, kg.train_data, device=dev, rel_balance_alpha=0.5)
se = StructuralPairwiseEngine(N, R, kg.train_data, ne, device=dev, knn_k=a.knn_k, ppr_alpha=a.ppr_alpha)
m = FuseLinkerV2(num_nodes=N, num_rels=R, graphtext_embeddings=gt, name_embeddings=ne, train_degree=kg.train_degree,
                 compact_graph=cg, struct_engine=se, dim=a.dim, inter_dim=a.inter_dim, rgcn_layers=a.rgcn_layers,
                 num_bases=a.num_bases, dropout=a.dropout, ppr_alpha=a.ppr_alpha, ppr_k=a.ppr_k, input_norm=a.input_norm,
                 freeze_llm=bool(a.freeze_llm), use_struct_pairwise=bool(a.use_struct_pairwise), use_e_id=bool(a.use_e_id),
                 use_rotate=bool(a.use_rotate), use_cplx_id=bool(a.use_cplx_id)).to(dev)
m.load_state_dict(c["state_dict"])
m.set_pairwise_active(summ["pairwise_used"], blend=summ["pairwise_blend"])
m.set_graphtext_embeddings(gt)
m.eval()
with torch.no_grad():
    ctx = m.prepare()

@torch.no_grad()
def score(q_e, q_r):
    return m.score_all(torch.tensor([q_e], device=dev), torch.tensor([q_r], device=dev), ctx)[0].double().cpu().numpy()

def status(pair):
    if pair in te_ctd: return "held-out test CtD"
    if pair in va_ctd: return "held-out valid CtD"
    return "novel" + (" (CpD known)" if pair in tr_cpd else "")

mode, ids = sys.argv[1], sys.argv[2:]
rows = []
for ent in ids:
    q = e2i[ent]
    if mode == "drug":
        s = score(q, CtD); cand = np.where(types == "Disease")[0]
        pair = lambda x: (q, int(x))
    else:
        s = score(q, CtD + R); cand = np.where(types == "Compound")[0]
        pair = lambda x: (int(x), q)
    known = [x for x in cand if pair(x) in tr_ctd]
    cand = np.array([x for x in cand if pair(x) not in tr_ctd])
    order = cand[np.argsort(-s[cand])]
    print(f"\n## {nm[ent]['name']} ({ent}) mode={mode}; train CtD removed: {[nm[i2e[x]]['name'] for x in known]}")
    print(f"   held-out CtD in candidate set: {[nm[i2e[x]]['name'] for x in cand if status(pair(x)).startswith('held')]}")
    for k, x in enumerate(order[:TOPK], 1):
        st = status(pair(x))
        print(f"{k:3d}  {nm[i2e[x]]['name']:45s} {s[x]:9.4f}  {st}")
        rows.append({"query": nm[ent]["name"], "query_id": ent, "mode": mode, "rank": k, "candidate": nm[i2e[x]]["name"],
                     "candidate_id": i2e[x], "score": float(s[x]), "status": st, "n_candidates": len(cand)})
tag = os.environ.get("CS8_TAG", mode)
with open(f"{OUT}/pred_{tag}.jsonl", "w") as f:
    for r in rows: f.write(json.dumps(r) + "\n")
