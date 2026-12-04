"""S4: non-FL++ baselines for new disease -> gene. Every hyper-parameter is chosen on DEV MRR (grid in out/s4_dev_grid.md);
the chosen configuration is then scored on all queries. Sparse baselines are tie-broken by popularity
(train disease_protein degree, then total train degree), as in case study #4.
Out: ranks/bl_<name>.npz (scores [Q, G], rank, q, ans, config), out/s4_dev_grid.md"""
import sys
import time

import numpy as np
import scipy.sparse as sp

sys.path.insert(0, __file__.rsplit("/", 1)[0])
sys.path.insert(0, "/home/anhlq/Documents/2026-ltt/case-study/primekg/scripts")
from common5 import *
import cs1_common as C1

kg = C1.get_kg()
N = kg.num_nodes
e2i = {e: i for i, e in enumerate(kg.ent)}
Q = load_queries()
NQ = len(Q)
genes = np.array([i for i, t in enumerate(kg.types) if t == "Gene"])
G = len(genes)
gpos = np.full(N, -1)
gpos[genes] = np.arange(G)
isdev = np.array([r["split"] == "dev" for r in Q])
ANS = [[gpos[e2i[a]] for a in r["ans"]] for r in Q]
rel = {n: i for i, n in enumerate(kg.rel_names)}
tr = kg.train_data


def adj(rname, sym=False):
    e = tr[tr[:, 1] == rel[rname]]
    A = sp.csr_matrix((np.ones(len(e), np.float32), (e[:, 0], e[:, 2])), shape=(N, N))
    if sym:
        A = A + A.T
    A.data[:] = 1.0
    return A.tocsr()


A_GD = adj("disease_protein")            # gene -> disease
A_DG = A_GD.T.tocsr()                     # disease -> gene
A_DP = adj("disease_phenotype_positive")  # disease -> phenotype
A_PG = adj("phenotype_protein").T.tocsr()  # phenotype -> gene   (stored gene -> phenotype)
A_PP = adj("phenotype_phenotype", sym=True)
A_DD = adj("disease_disease", sym=True)
A_GGx = adj("protein_protein", sym=True)
gdeg = np.asarray(A_DG.sum(0)).ravel()[genes]
tdeg = kg.train_degree[genes].astype(np.float64)
KEY2 = gdeg * 1e5 + tdeg   # popularity tie-break key

# query phenotype indicator X [NQ, N]
rows, cols = [], []
for qi, r in enumerate(Q):
    for p in r["hpo_pk"].split("|"):
        if p:
            rows.append(qi)
            cols.append(e2i[p])
X = sp.csr_matrix((np.ones(len(rows), np.float32), (rows, cols)), shape=(NQ, N))


def ranks(S, tieb=True):
    """filtered rank per (query, answer) pair; S [NQ, G]."""
    out = []
    for qi in range(NQ):
        s = S[qi]
        for a in ANS[qi]:
            oth = np.zeros(G, bool)
            oth[[b for b in ANS[qi] if b != a]] = True
            sa = s[a]
            if tieb:
                gt = (s > sa) | ((s == sa) & (KEY2 > KEY2[a]))
                eq = (s == sa) & (KEY2 == KEY2[a])
            else:
                gt, eq = s > sa, s == sa
            out.append((qi, a, 1 + (gt & ~oth).sum() + 0.5 * ((eq & ~oth).sum() - 1)))
    return out


def dev_mrr(rk):
    v = [1 / r for q, a, r in rk if isdev[q]]
    return float(np.mean(v))


GRID = []
RESULT = {}


def pick(name, configs, fn, tieb=True):
    """configs: list of dicts; fn(cfg) -> S [NQ, G]. Chooses the config with the best DEV MRR, saves it."""
    best = None
    for cfg in configs:
        t0 = time.time()
        S = np.asarray(fn(cfg), dtype=np.float64)
        rk = ranks(S, tieb)
        m = dev_mrr(rk)
        GRID.append((name, json.dumps(cfg), m))
        print(f"  {name} {cfg} DEV MRR {m:.4f} ({time.time() - t0:.0f}s)", flush=True)
        if best is None or m > best[0]:
            best = (m, cfg, S, rk)
    m, cfg, S, rk = best
    np.savez_compressed(f"{RANKS}/bl_{name}.npz", scores=S.astype(np.float32), genes=genes, q=np.array([r[0] for r in rk]),
                        ans=genes[np.array([r[1] for r in rk])], rank=np.array([r[2] for r in rk]), config=json.dumps(cfg))
    RESULT[name] = (cfg, m)
    print(f"=> {name}: {cfg} DEV MRR {m:.4f}", flush=True)


def dense(M):
    return np.asarray(M.todense()) if sp.issparse(M) else np.asarray(M)


# ---------------------------------------------------------------- Pop
pick("pop", [{}], lambda c: np.tile(gdeg, (NQ, 1)))

# ---------------------------------------------------------------- PhenoCopy (exact PrimeKG phenotype nodes, Jaccard) and -prop (HPO simGIC)
dis_with_gene = np.where(np.asarray(A_DG.sum(1)).ravel() > 0)[0]
B = A_DG[dis_with_gene][:, genes].tocsr()   # [D, G]


def agg(sim, how):
    """sim [NQ, D] -> gene scores [NQ, G]."""
    if how == "max":
        out = np.zeros((NQ, G))
        Bc = B.tocsc()
        for g in range(G):
            d = Bc.indices[Bc.indptr[g]:Bc.indptr[g + 1]]
            if len(d):
                out[:, g] = sim[:, d].max(1)
        return out
    if how == "sum":
        return dense(sp.csr_matrix(sim) @ B)
    raise ValueError(how)


Pd = A_DP[dis_with_gene].tocsr()
inter = dense(X @ Pd.T)
nq = np.asarray(X.sum(1)).ravel()[:, None]
nd = np.asarray(Pd.sum(1)).ravel()[None, :]
jac = inter / np.maximum(nq + nd - inter, 1)
pick("phenocopy", [{"agg": a} for a in ("max", "sum")], lambda c: agg(jac, c["agg"]))

HP = parse_obo(HPOBO, "HP")
alt2 = {a: h for h, t in HP.items() for a in t["alt"]}
anc_cache = {}


def ancestors(h):
    h = alt2.get(h, h)
    if h in anc_cache:
        return anc_cache[h]
    out, st = {h}, list(HP.get(h, {}).get("isa", []))
    while st:
        p = st.pop()
        if p not in out:
            out.add(p)
            st.extend(HP.get(p, {}).get("isa", []))
    anc_cache[h] = out
    return out


nodes = {r["node_index"]: r for r in primekg_nodes()}
pheno_hpo = {i: int(nodes[kg.ent[i]]["node_id"]) for i in range(N) if kg.types[i] == "Phenotype" and nodes[kg.ent[i]]["node_id"].isdigit()}
terms = sorted(HP)
tpos = {h: j for j, h in enumerate(terms)}


def closure_rows(sets):
    r, c = [], []
    for i, s in enumerate(sets):
        acc = set()
        for h in s:
            acc |= ancestors(h)
        for h in acc:
            if h in tpos:
                r.append(i)
                c.append(tpos[h])
    return sp.csr_matrix((np.ones(len(r), np.float32), (r, c)), shape=(len(sets), len(terms)))


d_sets = [[pheno_hpo[j] for j in Pd.indices[Pd.indptr[i]:Pd.indptr[i + 1]] if j in pheno_hpo] for i in range(Pd.shape[0])]
q_sets = [r["hpo_all_l"] for r in Q]
Dc = closure_rows(d_sets)
Qc = closure_rows(q_sets)
# IC over every PrimeKG train disease with phenotypes (not just gene-linked ones)
all_d = np.where(np.asarray(A_DP.sum(1)).ravel() > 0)[0]
Ac = closure_rows([[pheno_hpo[j] for j in A_DP.indices[A_DP.indptr[i]:A_DP.indptr[i + 1]] if j in pheno_hpo] for i in all_d])
freqt = np.asarray(Ac.sum(0)).ravel()
IC = -np.log((freqt + 1) / (len(all_d) + 1))
inter_ic = dense(Qc @ sp.diags(IC) @ Dc.T)
sq = (Qc @ IC)[:, None]
sd = (Dc @ IC)[None, :]
gic = inter_ic / np.maximum(sq + sd - inter_ic, 1e-9)
pick("phenocopy_prop", [{"agg": a} for a in ("max", "sum")], lambda c: agg(gic, c["agg"]))
del inter_ic

# ---------------------------------------------------------------- metapath walk counts (DWWC; node repeats allowed)


def dnorm(A, w):
    r = np.asarray(A.sum(1)).ravel()
    c = np.asarray(A.sum(0)).ravel()
    return (sp.diags(np.power(np.maximum(r, 1), -w)) @ A @ sp.diags(np.power(np.maximum(c, 1), -w))).tocsr()


MP = {
    "DPG": ["PG"], "DPDG": ["PD", "DG"], "DPPG": ["PP", "PG"], "DPPDG": ["PP", "PD", "DG"],
    "DPDDG": ["PD", "DD", "DG"], "DPDGG": ["PD", "DG", "GG"], "DPGG": ["PG", "GG"],
}
mp_feat = {}


def mp_scores(name, w):
    key = (name, w)
    if key not in mp_feat:
        mats = {"PG": A_PG, "PD": A_DP.T.tocsr(), "DG": A_DG, "PP": A_PP, "DD": A_DD, "GG": A_GGx}
        Y = X.copy()
        for step in MP[name]:
            Y = Y @ dnorm(mats[step], w)
        mp_feat[key] = dense(Y[:, genes])
    return mp_feat[key]


pick("metapath", [{"mp": m, "w": w} for m in MP for w in (0.0, 0.4, 0.7)], lambda c: mp_scores(c["mp"], c["w"]))

# LR over all metapath features at the chosen damping (+ log gene degree); DEV estimate by 5-fold CV over DEV queries,
# TEST scored by the model fit on all of DEV.
rng = np.random.RandomState(0)


def lr_feats(w):
    F = [np.log1p(mp_scores(m, w) / max(mp_scores(m, w).max(), 1e-12) * 1e3) for m in MP]
    F.append(np.tile(np.log1p(gdeg), (NQ, 1)))
    return np.stack(F, -1)  # [NQ, G, f]


def fit_lr(F, qs, l2=1e-3, it=500):
    Xs, ys = [], []
    for qi in qs:
        neg = rng.choice(G, 200, replace=False)
        for a in ANS[qi]:
            Xs.append(F[qi, a])
            ys.append(1.0)
        Xs.append(F[qi, neg])
        ys.extend([0.0] * len(neg))
    Xm = np.vstack([x if x.ndim == 2 else x[None] for x in Xs])
    y = np.array(ys)
    mu, sd = Xm.mean(0), Xm.std(0) + 1e-9
    Z = (Xm - mu) / sd
    wv = np.zeros(Z.shape[1])
    b = 0.0
    pw = (len(y) - y.sum()) / y.sum()
    for _ in range(it):
        p = 1 / (1 + np.exp(-(Z @ wv + b)))
        g = (p - y) * np.where(y > 0, pw, 1.0)
        wv -= 0.1 * (Z.T @ g / len(y) + l2 * wv)
        b -= 0.1 * g.mean()
    return lambda Fq: ((Fq - mu) / sd) @ wv + b, wv


def lr_scores(cfg):
    F = lr_feats(cfg["w"])
    S = np.zeros((NQ, G))
    dq = np.where(isdev)[0]
    folds = np.array_split(rng.permutation(dq), 5)
    for k in range(5):
        f, _ = fit_lr(F, np.concatenate([folds[j] for j in range(5) if j != k]))
        for qi in folds[k]:
            S[qi] = f(F[qi])
    f, wv = fit_lr(F, dq)
    for qi in np.where(~isdev)[0]:
        S[qi] = f(F[qi])
    print("    LR weights", dict(zip(list(MP) + ["log_gdeg"], np.round(wv, 3))))
    return S


pick("metapath_lr", [{"w": w} for w in (0.0, 0.4, 0.7)], lr_scores)

# ---------------------------------------------------------------- PPR from the query's phenotype nodes
BIO = ["disease_phenotype_positive", "disease_protein", "phenotype_protein", "phenotype_phenotype", "disease_disease", "protein_protein"]


def walk_matrix(relset):
    m = np.isin(tr[:, 1], [rel[r] for r in relset]) if relset else np.ones(len(tr), bool)
    e = tr[m]
    A = sp.csr_matrix((np.ones(len(e), np.float32), (e[:, 0], e[:, 2])), shape=(N, N))
    A = A + A.T
    A.data[:] = 1.0
    d = np.asarray(A.sum(1)).ravel()
    return (sp.diags(1 / np.maximum(d, 1)) @ A).T.tocsr()  # column-stochastic transpose: x_{t+1} = P^T x_t


PT = {}


def ppr(cfg):
    g = cfg["graph"]
    if g not in PT:
        PT[g] = walk_matrix(None if g == "all" else BIO)
    S0 = dense(X.T).astype(np.float32)
    S0 /= np.maximum(S0.sum(0, keepdims=True), 1)
    x = S0.copy()
    a = cfg["alpha"]
    for _ in range(30):
        x = a * S0 + (1 - a) * (PT[g] @ x)
    return x[genes].T


pick("ppr", [{"graph": g, "alpha": a} for g in ("bio", "all") for a in (0.15, 0.3, 0.5)], ppr)

# ---------------------------------------------------------------- text: nncopy and text-only
nm = np.load(f"{FLD}/fp_name_rich_pubmedbert_768.npy", mmap_mode="r")
NEWT = {t: np.load(f"{EMB}/new_name_{t}.npy") for t in ("T1", "T2")}
Dn = np.asarray(nm[dis_with_gene], np.float32)
Dn /= np.linalg.norm(Dn, axis=1, keepdims=True)
Gn = np.asarray(nm[genes], np.float32)
Gn /= np.linalg.norm(Gn, axis=1, keepdims=True)
simDT = {t: NEWT[t] @ Dn.T for t in NEWT}


def nncopy(cfg):
    s = simDT[cfg["text"]]
    k = cfg["k"]
    top = np.argsort(-s, 1)[:, :k]
    W = np.zeros_like(s)
    np.put_along_axis(W, top, np.take_along_axis(s, top, 1), 1)
    return dense(sp.csr_matrix(W) @ B)


pick("nncopy", [{"text": t, "k": k} for t in ("T1", "T2") for k in (1, 3, 5, 10, 20, 50)], nncopy)
pick("text", [{"text": t} for t in ("T1", "T2")], lambda c: NEWT[c["text"]] @ Gn.T, tieb=False)

# ---------------------------------------------------------------- name-series sibling copy
SER = re.compile(r"^(.*?)[ ,]+(?:type )?\d+[A-Za-z]?$")
pk_dis_rows = [i for i in dis_with_gene]
stem_of = {}
for j, i in enumerate(pk_dis_rows):
    nm_ = nodes[kg.ent[i]]["node_name"].strip()
    m = SER.match(nm_)
    if m:
        stem_of.setdefault(m.group(1).strip().lower(), []).append(j)
    # PrimeKG groups numbered subtypes into one node named by the bare stem (e.g. "combined oxidative phosphorylation deficiency")
    stem_of.setdefault(nm_.lower(), []).append(j)


def sibling(cfg):
    W = np.zeros((NQ, len(pk_dis_rows)))
    for qi, r in enumerate(Q):
        st = r["series_stem"].lower().strip()
        if st and st in stem_of:
            W[qi, stem_of[st]] = 1.0
    return dense(sp.csr_matrix(W) @ B)


pick("siblingcopy", [{}], sibling)
cover = sum(1 for r in Q if r["series_stem"].lower().strip() in stem_of)

# ---------------------------------------------------------------- MONDO parent / ontology-sibling copy
M = parse_obo(MONDO, "MONDO")
pk_mondo = {}
for r in nodes.values():
    if r["node_type"] == "disease":
        for x in r["node_id"].split("_"):
            if x.isdigit():
                pk_mondo[int(x)] = e2i[r["node_index"]]
row_of = {i: j for j, i in enumerate(pk_dis_rows)}
children = C.defaultdict(list)
for mid, t in M.items():
    for p in t["isa"]:
        children[p].append(mid)


def nearest_pk_anc(m):
    out, seen, st = set(), set(), list(M[m]["isa"])
    while st:
        p = st.pop()
        if p in seen:
            continue
        seen.add(p)
        if p in pk_mondo:
            out.add(p)
        else:
            st.extend(M.get(p, {}).get("isa", []))
    return out


desc_cache = {}


def pk_desc(a):
    if a not in desc_cache:
        out, st = set(), [a]
        while st:
            x = st.pop()
            for c in children.get(x, []):
                if c not in out:
                    out.add(c)
                    st.append(c)
        desc_cache[a] = {pk_mondo[x] for x in out if x in pk_mondo}
    return desc_cache[a]


def parent(cfg):
    W = np.zeros((NQ, len(pk_dis_rows)))
    for qi, r in enumerate(Q):
        for a in nearest_pk_anc(int(r["mondo"])):
            ai = pk_mondo[a]
            if cfg["mode"] == "parent":
                if ai in row_of:
                    W[qi, row_of[ai]] += 1
            else:
                ds = [row_of[d] for d in pk_desc(a) | {ai} if d in row_of]
                if 0 < len(ds) <= cfg["maxdesc"]:
                    W[qi, ds] += 1.0 / len(ds)
    return dense(sp.csr_matrix(W) @ B)


pick("parentcopy", [{"mode": "parent"}], parent)
pick("ontosibcopy", [{"mode": "sib", "maxdesc": k} for k in (20, 100, 500, 5000)], parent)

L = ["# S4 — baselines, DEV grid (MRR, filtered, all PrimeKG genes)", "",
     f"- SiblingCopy coverage: {cover}/{NQ} queries have a PrimeKG name-series sibling with a gene", "",
     "| baseline | config | DEV MRR |", "|---|---|---|"]
for n, c, m in GRID:
    L.append(f"| {n} | `{c}` | {m:.4f} |")
L += ["", "## chosen", ""] + [f"- **{n}**: `{json.dumps(c)}` DEV MRR {m:.4f}" for n, (c, m) in RESULT.items()]
open(f"{OUT}/s4_dev_grid.md", "w").write("\n".join(L) + "\n")
print("\n".join(L[-len(RESULT):]))
