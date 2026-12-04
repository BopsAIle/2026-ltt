"""Drug->target: sibling-family split + a non-learned 'family copy' baseline (score = # of the drug's train targets
sharing an HGNC gene-family label or >=3-letter symbol stem with the candidate; tie-break = PPR-rw from the drug),
tc protocol. Same family definition as data_local_mining/famcheck.py."""
import sys, os, re, json, numpy as np, torch, scipy.sparse as sp
sys.path.insert(0, "/home/anhlq/Documents/2026-ltt"); os.environ.setdefault("DGLBACKEND", "pytorch")
from fuselinker_plus import data as fdata, evaluate as fev
from niche_stats import compare, fmt
from scipy.stats import rankdata
torch.set_num_threads(12)
for ds, rn in [("kegg50k", "DRUG_TARGET_GENE"), ("hetionet_aligned", "CbG")]:
    S = np.load(f"scores_{ds}.npz"); Q = S["Q"]; RN = list(S["rel_names"]); r = RN.index(rn); types = S["types"]
    P = np.load(f"/home/anhlq/Documents/2026-ltt/research_notes/Case study mới cho FuseLinker/data_local_mining/perquery_{ds}.npz")
    clean = ~(P["lexleak"] | P["pairleak"] | P["alias"])[S["qidx"]]
    kg = fdata.load_kg(ds); N = kg.num_nodes; tr = np.asarray(kg.train_data)
    ENT = [str(kg.kg.index2entity[i]) for i in range(N)]; NJ = json.load(open(f"{kg.data_dir}/fp_names_rich.json"))
    def fam(i):
        p = NJ.get(ENT[i], {}).get("profile") or ""
        m = re.search(r"Gene family: ([^.]*)\.", p); s = set(x.strip() for x in m.group(1).split(";")) if m else set()
        sym = (NJ.get(ENT[i], {}).get("name") or "").split(" (")[0]
        st = re.match(r"[A-Z]+", sym); s2 = {"stem:" + st.group(0)} if st and len(st.group(0)) >= 3 else set()
        return s | s2
    FAM = [fam(i) for i in range(N)]
    tgt = {}
    for h, rr, t in tr.tolist():
        if rr == r: tgt.setdefault(h, []).append(t)
    ix = np.where((Q[:, 1] == r) & (Q[:, 3] == 1))[0]
    # candidate set (tc): node types that fill the tail slot of r in train
    ttypes = set(types[tr[tr[:, 1] == r, 2]]); cand = np.where(np.isin(types, list(ttypes)))[0]
    tails, _ = fev._known_index(kg.total_data)
    A = sp.coo_matrix((np.ones(len(tr), np.float32), (tr[:, 0], tr[:, 2])), shape=(N, N)).tocsr(); A = ((A + A.T) > 0).astype(np.float32).tocoo()
    dA = np.asarray(A.sum(1)).ravel()
    Op = torch.sparse_coo_tensor(torch.as_tensor(np.stack([A.row, A.col]), dtype=torch.long), torch.as_tensor(1.0 / np.maximum(dA[A.col], 1), dtype=torch.float32), (N, N)).coalesce().to_sparse_csr()
    ranks = np.empty(len(ix)); sib = np.zeros(len(ix), bool)
    for s in range(0, len(ix), 256):
        jj = ix[s:s + 256]; qb = Q[jj, 0]
        x = torch.zeros(N, len(qb)); x[qb, torch.arange(len(qb))] = 1; z = x.clone()
        for _ in range(20): z = 0.85 * (Op @ z) + 0.15 * x
        ppr = z.t().double().numpy()
        for k, j in enumerate(jj):
            q, a = int(Q[j, 0]), int(Q[j, 2]); tf = [FAM[t] for t in tgt.get(q, [])]
            sc = np.full(N, -np.inf)
            fc = np.array([sum(bool(FAM[c] & f) for f in tf) for c in cand], float)
            sc[cand] = fc + 1e-3 * rankdata(ppr[k, cand]) / len(cand)
            sib[s + k] = sum(bool(FAM[a] & f) for f in tf) > 0
            if a not in set(cand): sc[a] = 0
            tg = sc[a]; kn = [c for c in tails.get((q, r), ()) if c != a]; sc[kn] = -np.inf
            ranks[s + k] = 1 + (sc > tg).sum() + 0.5 * ((sc == tg).sum() - 1)
    fl = np.stack([S[f"flpp_s{x}__tc"][ix] for x in (42, 43, 44)])
    base = {k: S[f"{k}__tc"][ix] for k in ("pop", "nncopy", "ppr", "pprrw", "ens", "ens3")}; base["famcopy"] = ranks
    G = Q[ix, 0]; c = clean[ix]
    print(f"\n== {ds} {rn} drug->gene, tc. sibling share (CLEAN) {sib[c].mean():.2f}; famcopy MRR {np.mean(1 / ranks):.3f}")
    for nm, m in (("ALL", np.ones(len(ix), bool)), ("CLEAN", c), ("CLEAN & sibling", c & sib), ("CLEAN & NO sibling", c & ~sib)):
        print(fmt(nm, compare(m, fl, base, G, 20)))
        print("   " + "  ".join(f"{k} {(1 / v[m]).mean():.3f}" for k, v in base.items()))
