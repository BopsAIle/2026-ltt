"""Non-learned baselines for PrimeKG c2 'answer seen' queries (query node unseen in train).
For an unseen query node u, NN(u) = k most name-similar SEEN nodes of the same type (cosine of fp_name_rich
PubMedBERT, as KLaR+NN).  Baselines (all Pop tie-break, ranked with case-study cs1_common.rank_queries ->
'full' = untyped filtered, 'tc' = type-constrained by slot):
  nncopy{k}   : score c = sum_j sim_j * 1[(nn_j, r, c) in train]  (relation- and side-specific)
  nncopyC10   : same with mean-centred embeddings (anisotropy fix)
  nnppr10     : random-walk PPR (alpha .15, K 20) on the undirected train graph seeded at NN(u) weighted by sim
  nnappnp10   : FL++'s APPNP operator (sym-norm A+I, alpha .15, K 10) seeded at NN(u)
  ens         : non-learned ensemble = mean of per-query rank-percentiles of nncopy10 and nnppr10 (+pop tiebreak)
usage: CUDA_VISIBLE_DEVICES= FuseLinker2026/.venv/bin/python pk_baselines.py [name_emb.npy override] [tag]
"""
import sys, os, time, numpy as np, torch, scipy.sparse as sp
sys.path.insert(0, "/home/anhlq/Documents/2026-ltt/case-study/primekg/scripts")
import cs1_common as C
torch.set_num_threads(16)
OUT = os.path.dirname(os.path.abspath(__file__))
kg = C.get_kg(); N = kg.num_nodes; R = kg.num_rels
q = np.load(f"{C.RANKS}/_queries.npz"); Q = q["Q"]
sel = np.load(f"{OUT}/pk_c2_sel_idx.npy"); Qs = Q[sel]
tag = sys.argv[2] if len(sys.argv) > 2 else "orig"
if len(sys.argv) > 1 and sys.argv[1] != "-":
    NM = np.load(sys.argv[1]).astype(np.float32)
else:
    NM = np.load(f"{kg.data_dir}/fp_name_rich_pubmedbert_768.npy").astype(np.float32)
tr = kg.train_data
cnt = np.zeros((2, R, N)); np.add.at(cnt[0], (tr[:, 1], tr[:, 0]), 1); np.add.at(cnt[1], (tr[:, 1], tr[:, 2]), 1)
POPN = cnt / (cnt.max() + 1.0)
seen = kg.seen; tid = kg.type_id


def knn(X, k):
    X = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-9)
    qn = np.unique(Qs[:, 0]); res = {}
    for t in np.unique(tid[qn]):
        cand = np.where(seen & (tid == t))[0]
        qq = qn[tid[qn] == t]
        S = X[qq] @ X[cand].T
        kk = min(k, len(cand))
        idx = np.argpartition(-S, kk - 1, axis=1)[:, :kk]
        for i, u in enumerate(qq):
            res[u] = (cand[idx[i]], S[i, idx[i]])
    return res


TR_T = [sp.csr_matrix((np.ones((tr[:, 1] == r).sum(), np.float32), (tr[tr[:, 1] == r, 0], tr[tr[:, 1] == r, 2])), shape=(N, N)) for r in range(R)]
TR_H = [m.T.tocsr() for m in TR_T]
A = sp.coo_matrix((np.ones(len(tr), np.float32), (tr[:, 0], tr[:, 2])), shape=(N, N)).tocsr()
A = ((A + A.T) > 0).astype(np.float32).tocsr(); dA = np.asarray(A.sum(1)).ravel()


def seeds_matrix(nn, qb):
    rows, cols, vals = [], [], []
    for j, u in enumerate(qb):
        c, s = nn[u]; s = np.maximum(s, 0)
        rows += [j] * len(c); cols += list(c); vals += list(s / max(s.sum(), 1e-9))
    return sp.csr_matrix((vals, (rows, cols)), shape=(len(qb), N), dtype=np.float32)


def nncopy_fn(nn):
    def f(qt, rt, side):
        qb, rb = qt.numpy(), rt.numpy(); W = seeds_matrix(nn, qb); out = np.zeros((len(qb), N))
        for r in np.unique(rb):
            m = np.where(rb == r)[0]
            out[m] = (W[m] @ (TR_H[r] if side == 0 else TR_T[r])).toarray()
        out += 1e-7 * POPN[side][rb]
        return torch.as_tensor(out)
    return f


def make_ppr(kind):
    Ac = A.tocoo()
    if kind == "appnp":
        rows = np.r_[Ac.row, np.arange(N)]; cols = np.r_[Ac.col, np.arange(N)]
        dinv = (dA + 1.0) ** -0.5; vals, K = dinv[rows] * dinv[cols], 10
    else:
        rows, cols = Ac.row, Ac.col; vals, K = 1.0 / np.maximum(dA[cols], 1), 20
    return torch.sparse_coo_tensor(torch.as_tensor(np.stack([rows, cols]), dtype=torch.long),
                                   torch.as_tensor(vals, dtype=torch.float32), (N, N)).coalesce().to_sparse_csr(), K


def ppr_fn(nn, kind):
    Op, K = make_ppr(kind)

    def f(qt, rt, side):
        qb, rb = qt.numpy(), rt.numpy()
        x = torch.as_tensor(seeds_matrix(nn, qb).T.toarray())
        z = x.clone()
        for _ in range(K): z = 0.85 * (Op @ z) + 0.15 * x
        S = z.t().double().numpy(); S[np.arange(len(qb)), qb] = 0
        S += 1e-12 * POPN[side][rb]     # ppr values can be ~1e-8; keep tiebreak far smaller
        return torch.as_tensor(S)
    return f


def pct(S):   # per-row rank percentile (higher score -> higher pct), ties averaged roughly via argsort of argsort
    o = np.argsort(np.argsort(S, axis=1, kind="stable"), axis=1)
    return o / S.shape[1]


def ens_fn(f1, f2):
    def f(qt, rt, side):
        a, b = f1(qt, rt, side).numpy(), f2(qt, rt, side).numpy()
        return torch.as_tensor(pct(a) + pct(b) + 1e-9 * POPN[side][rt.numpy()])
    return f


res = {}
t0 = time.time()
nn = {k: knn(NM, k) for k in (1, 10, 30)}
nnc = knn(NM - NM.mean(0, keepdims=True), 10)
print("knn done", time.time() - t0, flush=True)
jobs = {"nncopy1": nncopy_fn(nn[1]), "nncopy10": nncopy_fn(nn[10]), "nncopy30": nncopy_fn(nn[30]),
        "nncopyC10": nncopy_fn(nnc), "nnppr10": ppr_fn(nn[10], "rw"), "nnappnp10": ppr_fn(nn[10], "appnp")}
jobs["ens"] = ens_fn(jobs["nncopy10"], jobs["nnppr10"])
only = os.environ.get("ONLY")
for name, f in jobs.items():
    if only and name not in only.split(","): continue
    full, tc = C.rank_queries(f, Qs, batch=256)
    res[name + "_full"], res[name + "_tc"] = full, tc
    print(f"{name}: full MRR {C.mrr(full):.4f}  tc MRR {C.mrr(tc):.4f}  ({time.time() - t0:.0f}s)", flush=True)
np.savez(f"{OUT}/pk_c2_baselines_{tag}.npz", sel=sel, **res)
