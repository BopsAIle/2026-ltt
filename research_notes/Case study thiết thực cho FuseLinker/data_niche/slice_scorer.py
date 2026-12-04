"""Score every test query of a dataset with FL++ (saved final embeddings, 3 seeds) and the strongest
non-learned baselines, under three candidate protocols. Query order = fuselinker_plus.evaluate.full_ranks
(all head queries, then all tail queries); rank = 1 + #greater + 0.5 #equal, filtered on train+valid+test.

protocols: u  = untyped (all nodes)
           tc = node types (fp_names_rich 'type') that fill slot (r, side) in train, + the answer
           sl = nodes that fill slot (r, side) in train, + the answer (scripts/mine.py 'typed 2')
models   : flpp_s{seed}; pop; nncopy (10 name-nearest SEEN nodes, cosine-weighted copy of their r-edges);
           ppr (FL++ APPNP operator: sym-norm A+I, a=.15, K=10), pprrw (random walk, a=.15, K=20), both on the
           undirected binary train graph, seeded at the query if seen else at its 10 name-nearest seen nodes;
           ens = average rank-percentile of nncopy and pprrw;  ens3 = nncopy + pprrw + ppr.
All baselines use a Pop tie-break (tiny epsilon).
usage: slice_scorer.py DATASET EMB_GLOB_PREFIX [RELS comma list or all]
"""
import os, sys, json, time, glob, numpy as np, torch, scipy.sparse as sp
from scipy.stats import rankdata
ROOT = "/home/anhlq/Documents/2026-ltt"; sys.path.insert(0, ROOT)
os.environ.setdefault("DGLBACKEND", "pytorch")
from fuselinker_plus import data as fdata, evaluate as fev
torch.set_num_threads(int(os.environ.get("NT", "12")))
OUT = os.path.dirname(os.path.abspath(__file__))
ds, embp = sys.argv[1], sys.argv[2]
rels_arg = sys.argv[3] if len(sys.argv) > 3 else "all"
kg = fdata.load_kg(ds); N, R = kg.num_nodes, kg.num_rels
RN = [kg.kg.index2relation[i][1] for i in range(R)]
te = np.asarray(kg.test_data, np.int64); E = len(te)
Qall = np.concatenate([np.stack([te[:, 2], te[:, 1], te[:, 0], np.zeros(E, np.int64)], 1),
                       np.stack([te[:, 0], te[:, 1], te[:, 2], np.ones(E, np.int64)], 1)])
keep = np.ones(2 * E, bool) if rels_arg == "all" else np.isin(Qall[:, 1], [RN.index(x) for x in rels_arg.split(",")])
qidx = np.where(keep)[0]; Q = Qall[qidx]
tails, heads = fev._known_index(kg.total_data)
names = json.load(open(f"{kg.data_dir}/fp_names_rich.json"))
ents = [str(kg.kg.index2entity[i]) for i in range(N)]
types = [names[e]["type"] if e in names else "?" for e in ents]
tl = sorted(set(types)); tid = np.array([tl.index(t) for t in types])
tr = np.asarray(kg.train_data); seen = kg.train_degree > 0
cnt = np.zeros((2, R, N)); np.add.at(cnt[0], (tr[:, 1], tr[:, 0]), 1); np.add.at(cnt[1], (tr[:, 1], tr[:, 2]), 1)
POPN = cnt / (cnt.max() + 1.0)
pres = np.zeros((2, R, len(tl)), bool)
pres[0][tr[:, 1], tid[tr[:, 0]]] = True; pres[1][tr[:, 1], tid[tr[:, 2]]] = True
# ---- text kNN over seen nodes
NM = np.load(f"{kg.data_dir}/fp_name_rich_pubmedbert_768.npy").astype(np.float32)
NM /= np.maximum(np.linalg.norm(NM, axis=1, keepdims=True), 1e-9)
seen_idx = np.where(seen)[0]; KNN = 10
uq = np.unique(Q[:, 0]); NNI, NNS = {}, {}
for s in range(0, len(uq), 2048):
    b = uq[s:s + 2048]; S = NM[b] @ NM[seen_idx].T
    S[seen_idx[None, :] == b[:, None]] = -np.inf
    ix = np.argpartition(-S, KNN, axis=1)[:, :KNN]
    for i, u in enumerate(b): NNI[u] = seen_idx[ix[i]]; NNS[u] = np.maximum(S[i, ix[i]], 0)
TR_T = [sp.csr_matrix((np.ones((tr[:, 1] == r).sum(), np.float32), (tr[tr[:, 1] == r, 0], tr[tr[:, 1] == r, 2])), shape=(N, N)) for r in range(R)]
TR_H = [m.T.tocsr() for m in TR_T]
A = sp.coo_matrix((np.ones(len(tr), np.float32), (tr[:, 0], tr[:, 2])), shape=(N, N)).tocsr()
A = ((A + A.T) > 0).astype(np.float32).tocsr(); dA = np.asarray(A.sum(1)).ravel()


def nnW(qb):
    rows = np.repeat(np.arange(len(qb)), KNN); cols = np.concatenate([NNI[u] for u in qb])
    vals = np.concatenate([NNS[u] for u in qb])
    return sp.csr_matrix((vals, (rows, cols)), shape=(len(qb), N))


def seedW(qb):
    W = nnW(qb).toarray(); W /= np.maximum(W.sum(1, keepdims=True), 1e-9)
    s = seen[qb]; W[s] = 0; W[np.where(s)[0], qb[s]] = 1.0
    return W


def f_nncopy(qb, rb, side):
    W = nnW(qb); out = np.zeros((len(qb), N))
    for r in np.unique(rb):
        m = np.where(rb == r)[0]; out[m] = (W[m] @ (TR_H[r] if side == 0 else TR_T[r])).toarray()
    return out + 1e-7 * POPN[side][rb]


def make_ppr(kind):
    Ac = A.tocoo()
    if kind == "ppr":
        rows = np.r_[Ac.row, np.arange(N)]; cols = np.r_[Ac.col, np.arange(N)]
        dinv = (dA + 1.0) ** -0.5; vals, K = dinv[rows] * dinv[cols], 10
    else:
        rows, cols = Ac.row, Ac.col; vals, K = 1.0 / np.maximum(dA[cols], 1), 20
    Op = torch.sparse_coo_tensor(torch.as_tensor(np.stack([rows, cols]), dtype=torch.long),
                                 torch.as_tensor(vals, dtype=torch.float32), (N, N)).coalesce().to_sparse_csr()

    def f(qb, rb, side):
        x = torch.as_tensor(seedW(qb).T, dtype=torch.float32); z = x.clone()
        for _ in range(K): z = 0.85 * (Op @ z) + 0.15 * x
        S = z.t().double().numpy(); S[np.arange(len(qb)), qb] = 0
        return S + 1e-12 * POPN[side][rb]
    return f


f_ppr, f_pprrw = make_ppr("ppr"), make_ppr("pprrw")
FL = {}
for p in sorted(glob.glob(embp + "*")):
    d = torch.load(p); sd = p.split("_s")[-1].split(".")[0].split("_")[0]
    FL[f"flpp_s{sd}"] = (d["emb"].double().numpy(), d["w"].double().numpy())
print("FL++ seeds", list(FL), "queries", len(Q), flush=True)


def f_fl(k):
    emb, w = FL[k]
    return lambda qb, rb, side: (emb[qb] * w[rb]) @ emb.T


def rk(sc, ans, filt_rows, filt_cols, mask):
    sc = sc.copy(); B = len(ans); ar = np.arange(B); tgt = sc[ar, ans].copy()
    sc[filt_rows, filt_cols] = -np.inf
    if mask is not None: sc[~mask] = -np.inf
    sc[ar, ans] = tgt
    return 1 + (sc > tgt[:, None]).sum(1) + 0.5 * ((sc == tgt[:, None]).sum(1) - 1)


models = list(FL) + ["pop", "nncopy", "ppr", "pprrw", "ens", "ens3"]
res = {f"{m}__{p}": np.empty(len(Q)) for m in models for p in ("u", "tc", "sl")}
t0 = time.time(); BS = 256
for side in (0, 1):
    ii = np.where(Q[:, 3] == side)[0]
    for s in range(0, len(ii), BS):
        jj = ii[s:s + BS]; qb, rb, ab = Q[jj, 0], Q[jj, 1], Q[jj, 2]
        fr, fc = [], []
        for j, (q, r, a) in enumerate(zip(qb.tolist(), rb.tolist(), ab.tolist())):
            kn = heads.get((r, q), ()) if side == 0 else tails.get((q, r), ())
            kn = [k for k in kn if k != a]; fr += [j] * len(kn); fc += kn
        fr, fc = np.array(fr, int), np.array(fc, int)
        mtc = pres[side][rb][:, tid]; mtc[np.arange(len(jj)), ab] = True
        msl = cnt[side][rb] > 0; msl[np.arange(len(jj)), ab] = True
        scores = {k: f_fl(k)(qb, rb, side) for k in FL}
        scores["pop"] = cnt[side][rb].astype(np.float64)
        scores["nncopy"] = f_nncopy(qb, rb, side); scores["ppr"] = f_ppr(qb, rb, side); scores["pprrw"] = f_pprrw(qb, rb, side)
        for p, msk in (("u", None), ("tc", mtc), ("sl", msl)):
            # percentile fusion computed inside the candidate set of each protocol
            pc = {}
            for k in ("nncopy", "ppr", "pprrw"):
                x = scores[k] if msk is None else np.where(msk, scores[k], -np.inf)
                pc[k] = rankdata(x, axis=1)
            ens = pc["nncopy"] + pc["pprrw"] + 1e-9 * POPN[side][rb]
            ens3 = ens + pc["ppr"]
            for k, sc in list(scores.items()) + [("ens", ens), ("ens3", ens3)]:
                res[f"{k}__{p}"][jj] = rk(sc, ab, fr, fc, msk)
    print(f"side {side} done {time.time() - t0:.0f}s", flush=True)
np.savez(f"{OUT}/scores_{ds}.npz", qidx=qidx, Q=Q, rel_names=np.array(RN), types=np.array(types), seen=seen, **res)
for k in res:
    if k.endswith("__tc") or k.startswith("flpp_s42"): print(k, "MRR %.4f" % (1 / res[k]).mean())
