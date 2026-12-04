"""Slice mining: per relation x direction and per answer-degree bucket, FL++ vs KLaR vs Pop vs
structural 2-hop baselines (path count PC, Adamic-Adar AA), all under full filtered ranking
(filter train+valid+test, half ties). Structural baselines are TYPE-CONSTRAINED (candidates = nodes that
fill slot (r, side) in train, + answer), i.e. deliberately stronger than the untyped protocol FL++ gets.
usage: mine.py DATASET
"""
import os, sys, json, time
import numpy as np, scipy.sparse as sp
ROOT = "/home/anhlq/Documents/2026-ltt"
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT); os.environ.setdefault("DGLBACKEND", "pytorch")
from fuselinker_plus import data as fdata
from fuselinker_plus import evaluate as fev

ds = sys.argv[1]
kg = fdata.load_kg(ds)
N, R = kg.num_nodes, kg.num_rels
tr, te = np.asarray(kg.train_data), np.asarray(kg.test_data)
E = len(te)
rel = [kg.kg.index2relation[i][1] for i in range(R)]
deg = np.asarray(kg.train_degree)
tails, heads = fev._known_index(kg.total_data)

# ---------------------------------------------------------------- model ranks [2E]
def L(p, key="ranks"):
    d = np.load(p); r = d[key]
    if "test" in d.files: assert np.array_equal(d["test"], te)
    if "triples" in d.files: assert np.array_equal(d["triples"], te)
    return r
RK = f"{HERE}/../ranks"; OUT = f"{HERE}/../out"; EMB = f"{HERE}/../emb"; CS = f"{ROOT}/case-study/suppkg/out"
if ds == "suppkg_v1":
    M = {"flpp": [L(f"{CS}/ranks_flplus_seed{s}.npz") for s in (42, 43, 44)],
         "klar": [L(f"{CS}/ranks_klar_seed{s}.npz") for s in (42, 43, 44)],
         "pop": [L(f"{CS}/ranks_pop.npz")]}
else:
    M = {"flpp": [L(f"{RK}/{ds}__flpp_s{s}.npz") for s in (42, 43, 44)],
         "klar": [L(f"{RK}/{ds}__klar_s{s}.npz") for s in (42, 43, 44)],
         "pop": [L(f"{RK}/{ds}__pop.npz")]}
    for f in sorted(os.listdir(RK)):
        if f.startswith(ds + "__abl_") and f.endswith(".npz"):
            M[f[len(ds) + 2:-4]] = [L(f"{RK}/{f}")]

# ---------------------------------------------------------------- structural baselines
cnt = np.zeros((2, R, N))           # [side, r, node] slot fill counts (side0 = head slot)
np.add.at(cnt[0], (tr[:, 1], tr[:, 0]), 1); np.add.at(cnt[1], (tr[:, 1], tr[:, 2]), 1)
und = np.r_[tr[:, [0, 2]], tr[:, [2, 0]]]
A = sp.csr_matrix((np.ones(len(und), np.float32), (und[:, 0], und[:, 1])), shape=(N, N))
A.data[:] = 1.0                                              # binary (distinct neighbours)
dA = np.asarray(A.sum(1)).ravel()
Waa = sp.diags(np.where(dA > 1, 1.0 / np.log(np.maximum(dA, 2)), 0.0).astype(np.float32))
AW = (A @ Waa).tocsr()

NAMEJ = json.load(open(f"{kg.data_dir}/fp_names_rich.json"))
ENT = [str(kg.kg.index2entity[i]) for i in range(N)]
NM = np.load(f"{kg.data_dir}/fp_name_rich_pubmedbert_768.npy").astype(np.float32)
assert NM.shape[0] == N
NM /= np.maximum(np.linalg.norm(NM, axis=1, keepdims=True), 1e-9)
TR_T = [sp.csr_matrix((np.ones((tr[:, 1] == r).sum(), np.float32), (tr[tr[:, 1] == r, 0], tr[tr[:, 1] == r, 2])), shape=(N, N)) for r in range(R)]
TR_H = [m.T.tocsr() for m in TR_T]
KNN = 10
def knn(qb):
    S = NM[qb] @ NM.T
    S[np.arange(len(qb)), qb] = -np.inf
    idx = np.argpartition(-S, KNN, axis=1)[:, :KNN]
    return idx, np.take_along_axis(S, idx, 1)

def score_batch(kind, qb, rb, side):
    if kind in ("pc", "aa"):
        M2 = ((AW if kind == "aa" else A)[qb] @ A).toarray().astype(np.float64)
        M2[np.arange(len(qb)), qb] = 0.0
        return M2
    if kind == "textcos":
        return (NM[qb] @ NM.T).astype(np.float64)
    if kind == "nncopy":                      # text-kNN copy: sum_{q' in kNN(q)} sim * 1[(q', r, c) in train]
        idx, sims = knn(qb)
        out = np.zeros((len(qb), N))
        for r in np.unique(rb):
            m = np.where(rb == r)[0]
            W = sp.csr_matrix((np.maximum(sims[m], 0).ravel(), (np.repeat(np.arange(len(m)), KNN), idx[m].ravel())), shape=(len(m), N))
            out[m] = (W @ (TR_H[r] if side == 0 else TR_T[r])).toarray()
        return out
    raise ValueError(kind)

def struct_ranks(kind):
    cache_f = f"{RK}/{ds}__struct_{kind}.npz"
    if os.path.exists(cache_f):
        return np.load(cache_f)["ranks"]
    out = np.empty(2 * E)
    B = 512
    for side in (0, 1):
        q = te[:, 2] if side == 0 else te[:, 0]
        ans = te[:, 0] if side == 0 else te[:, 2]
        for st in range(0, E, B):
            qb, ab, rb = q[st:st + B], ans[st:st + B], te[st:st + B, 1]
            pop = cnt[side][rb]
            s = score_batch(kind, qb, rb, side) * 1e6 + pop      # lexicographic: signal, then popularity
            cand = pop > 0
            cand[np.arange(len(qb)), ab] = True
            tgt = s[np.arange(len(qb)), ab].copy()
            s[~cand] = -np.inf
            for i in range(len(qb)):
                h, r, t = te[st + i]
                kn = heads.get((r, t), ()) if side == 0 else tails.get((h, r), ())
                kn = [k for k in kn if k != ab[i]]
                if kn: s[i, kn] = -np.inf
            gt = (s > tgt[:, None]).sum(1); eq = (s == tgt[:, None]).sum(1) - 1
            out[side * E + st: side * E + st + len(qb)] = 1 + gt + 0.5 * eq
    np.savez(cache_f, ranks=out)
    return out

# ---------------------------------------------------------------- A3 additions (case study B rerun)
# ppr   : FL++'s own APPNP operator seeded at the query (sym-norm A+I, alpha 0.15, K 10)
# pprrw : random-walk PPR (P = D^-1 A, alpha 0.15, K 20)
# both under the SAME slot protocol + EXACT lexicographic Pop tie-break (the 1e6 trick breaks for PPR's tiny scores).
# flppslot: FL++ (3 seeds) re-ranked under that same slot protocol (no tie-break), so FL++ gets the
#           type constraint the baselines get. Plain "flpp" stays the original untyped FL++ ranking.
import torch
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CNTt = torch.as_tensor(cnt, device=DEV)
TE = torch.as_tensor(te, device=DEV)

def slot_ranks(score_fn, tiebreak, cache_f):
    if os.path.exists(cache_f):
        return np.load(cache_f)["ranks"]
    out = np.empty(2 * E); B = 512
    for side in (0, 1):
        for st in range(0, E, B):
            b = TE[st:st + B]; n = len(b); ar = torch.arange(n, device=DEV)
            qb = b[:, 2] if side == 0 else b[:, 0]; ab = b[:, 0] if side == 0 else b[:, 2]
            s = score_fn(qb, b[:, 1], side).double()
            pop = CNTt[side][b[:, 1]]
            tgt = s[ar, ab].clone(); pt = pop[ar, ab]
            s[pop <= 0] = float("-inf")
            for i, (h, r, t) in enumerate(b.tolist()):
                kn = heads.get((r, t), ()) if side == 0 else tails.get((h, r), ())
                kn = [k for k in kn if k != (h if side == 0 else t)]
                if kn: s[i, kn] = float("-inf")
            s[ar, ab] = tgt
            if tiebreak:
                same = s == tgt[:, None]
                gt = (s > tgt[:, None]).sum(1) + (same & (pop > pt[:, None])).sum(1)
                eq = (same & (pop == pt[:, None])).sum(1) - 1
            else:
                gt = (s > tgt[:, None]).sum(1); eq = (s == tgt[:, None]).sum(1) - 1
            out[side * E + st: side * E + st + n] = (1 + gt + 0.5 * eq).cpu().numpy()
    np.savez(cache_f, ranks=out)
    return out

def make_ppr(kind):
    Ac = A.tocoo()
    if kind == "ppr":
        rows = np.r_[Ac.row, np.arange(N)]; cols = np.r_[Ac.col, np.arange(N)]
        dinv = (dA + 1.0) ** -0.5; vals, K = dinv[rows] * dinv[cols], 10
    else:
        rows, cols = Ac.row, Ac.col; vals, K = 1.0 / np.maximum(dA[cols], 1), 20
    Op = torch.sparse_coo_tensor(torch.as_tensor(np.stack([rows, cols]), dtype=torch.long),
                                 torch.as_tensor(vals, dtype=torch.float32), (N, N)).coalesce().to(DEV)
    def fn(qb, rb, side):
        x = torch.zeros(N, len(qb), device=DEV); x[qb, torch.arange(len(qb), device=DEV)] = 1.0
        z = x.clone()
        for _ in range(K): z = 0.85 * torch.sparse.mm(Op, z) + 0.15 * x
        S = z.t().double(); S[torch.arange(len(qb), device=DEV), qb] = 0.0
        return S
    return fn

def make_flpp(seed):
    d = torch.load(f"{EMB}/{ds}__flpp_s{seed}_emb.pt", map_location=DEV); emb, w = d["emb"].to(DEV), d["w"].to(DEV)
    return lambda qb, rb, side: (emb[qb] * w[rb]) @ emb.t()

t0 = time.time()
for kk in ("pc", "aa", "textcos", "nncopy"): M[kk] = [struct_ranks(kk)]
if ds != "suppkg_v1":
    for kk in ("ppr", "pprrw"):
        M[kk] = [slot_ranks(make_ppr(kk), True, f"{RK}/{ds}__struct_{kk}.npz")]
    M["flppslot"] = [slot_ranks(make_flpp(s), False, f"{RK}/{ds}__flppslot_s{s}.npz") for s in (42, 43, 44)]
print("struct done %.0fs" % (time.time() - t0), flush=True)

# also: does the answer have >=1 2-hop path to the query? (shortcut flag)
def has_path_flags():
    f = np.zeros(2 * E, bool)
    for side in (0, 1):
        q = te[:, 2] if side == 0 else te[:, 0]; ans = te[:, 0] if side == 0 else te[:, 2]
        for st in range(0, E, 2048):
            M2 = (A[q[st:st + 2048]] @ A)
            f[side * E + st: side * E + st + len(M2.indptr) - 1] = np.asarray(M2[np.arange(M2.shape[0]), ans[st:st + 2048]]).ravel() > 0
    return f
path2 = has_path_flags()

import re
def core(i):
    n = NAMEJ.get(ENT[i], {}).get("name", "") or ""
    c = n.split(" (")[0].strip().lower()
    return c if len(c) >= 3 else ""
def prof(i):
    d = NAMEJ.get(ENT[i], {}); return ((d.get("profile") or "") + " " + (d.get("name") or "")).lower()
_cores = [core(i) for i in range(N)]
def lex_in(c, text):
    if not c: return False
    return re.search(r"(?<![a-z0-9])" + re.escape(c) + r"(?![a-z0-9])", text) is not None
pair_tr = set(map(tuple, tr[:, [0, 2]].tolist())) | set(map(tuple, tr[:, [2, 0]].tolist()))
SALT = set("hydrochloride dihydrochloride hydrate monohydrate dihydrate trihydrate hemihydrate sesquihydrate anhydrous sodium disodium potassium calcium magnesium mesylate mesilate maleate sulfate sulphate acetate tartrate bitartrate citrate fumarate succinate phosphate besylate besilate bromide hydrobromide chloride nitrate lactate gluconate tosylate tosilate oxalate malate hyclate hydrogen dipropionate propionate valerate butyrate benzoate pamoate embonate palmitate stearate decanoate enanthate cypionate jan usp inn ban nf ophthalmic injection".split())
def norm_name(i):
    n = (NAMEJ.get(ENT[i], {}).get("name", "") or "").lower()
    n = re.sub(r"\(.*?\)", " ", n)
    toks = [t for t in re.findall(r"[a-z0-9]+", n) if t not in SALT]
    return " ".join(toks) if toks else ENT[i]
NORM = [norm_name(i) for i in range(N)]
GROUP = {}
for i, nn_ in enumerate(NORM): GROUP.setdefault(nn_, []).append(i)
GROUP = {k: v for k, v in GROUP.items() if len(v) > 1}
print("alias groups (same normalised name):", len(GROUP), "nodes", sum(len(v) for v in GROUP.values()), flush=True)
lexleak = np.zeros(2 * E, bool); pairleak = np.zeros(2 * E, bool); alias = np.zeros(2 * E, bool)
_profc = {}
def P_(i):
    if i not in _profc: _profc[i] = prof(i)
    return _profc[i]
for side_ in (0, 1):
    for st in range(0, E, 512):
        b = te[st:st + 512]
        qb = b[:, 2] if side_ == 0 else b[:, 0]; ab = b[:, 0] if side_ == 0 else b[:, 2]
        idx, sims = knn(qb)
        for i, (h, r, t) in enumerate(b.tolist()):
            q, a = int(qb[i]), int(ab[i]); k = side_ * E + st + i
            lexleak[k] = lex_in(_cores[a], P_(q)) or lex_in(_cores[q], P_(a))
            pairleak[k] = (q, a) in pair_tr
            mat = TR_H[r] if side_ == 0 else TR_T[r]
            # alias: a node with the same normalised name as q (resp. a) carries the same edge in train
            if any(mat[j, a] > 0 for j in GROUP.get(NORM[q], ()) if j != q) or \
               any(mat[q, j] > 0 for j in GROUP.get(NORM[a], ()) if j != a):
                alias[k] = True
clean = ~lexleak & ~pairleak & ~alias
print("leak flags: lex %.3f pair %.3f alias %.3f clean %.3f" % (lexleak.mean(), pairleak.mean(), alias.mean(), clean.mean()), flush=True)

# ---------------------------------------------------------------- grouping
side = np.r_[np.zeros(E, int), np.ones(E, int)]
qrel = np.r_[te[:, 1], te[:, 1]]
qnode = np.r_[te[:, 2], te[:, 0]]; anode = np.r_[te[:, 0], te[:, 2]]
seen = deg > 0
nseen = seen[te[:, 0]].astype(int) + seen[te[:, 2]].astype(int)
sl = np.r_[nseen, nseen]
adeg = deg[anode]; qdeg = deg[qnode]
bucket = np.where(adeg <= 2, "a<=2", np.where(adeg <= 10, "a3-10", "a>10"))

RR = {k: np.stack([1.0 / r for r in v]) for k, v in M.items()}       # [seeds, 2E]
rr_f = RR["flpp"].mean(0)
rng = np.random.default_rng(0)

def boot_ci(d, n=1000):
    if len(d) < 2: return (np.nan, np.nan)
    idx = rng.integers(0, len(d), size=(n, len(d)))
    m = d[idx].mean(1)
    return tuple(np.percentile(m, [2.5, 97.5]))

def wins(a, b, tol=1e-12):
    return int((a > b + tol).sum()), int((b > a + tol).sum())

from scipy.stats import wilcoxon
def row_for(mask, label):
    n = int(mask.sum())
    row = {"group": label, "n": n}
    for k in ["flpp", "flppslot", "klar", "pop", "pc", "aa", "textcos", "nncopy", "ppr", "pprrw"] + [k for k in M if k.startswith("abl_")]:
        if k not in RR: continue
        per = RR[k][:, mask].mean(1)
        row[f"MRR_{k}"] = float(per.mean())
        if k in ("flpp", "flppslot", "klar"):
            row[f"MRR_{k}_min"] = float(per.min()); row[f"MRR_{k}_max"] = float(per.max())
        if k in ("flpp", "klar", "pop", "pc"):
            row[f"H10_{k}"] = float((np.stack(M[k])[:, mask] <= 10).mean())
    bases = {k: RR[k].mean(0)[mask] for k in ("klar", "pop", "pc", "aa", "textcos", "nncopy", "ppr", "pprrw") if k in RR}
    best_k = max(bases, key=lambda k: bases[k].mean())
    row["best_base"] = best_k
    d = rr_f[mask] - bases[best_k]
    row["d_vs_best"] = float(d.mean()); row["ci_lo"], row["ci_hi"] = boot_ci(d)
    # per-seed minimum gain vs best baseline (robustness across seeds)
    row["d_vs_best_minseed"] = float((RR["flpp"][:, mask] - bases[best_k][None]).mean(1).min())
    if "flppslot" in RR:   # fair version: FL++ under the same slot protocol as the baselines
        fs = RR["flppslot"].mean(0)[mask]; ds_ = fs - bases[best_k]
        row["d_slot_vs_best"] = float(ds_.mean()); row["slot_ci_lo"], row["slot_ci_hi"] = boot_ci(ds_)
        row["d_slot_minseed"] = float((RR["flppslot"][:, mask] - bases[best_k][None]).mean(1).min())
        w_, l_ = wins(fs, bases[best_k]); row["W/L_slot_best"] = f"{w_}/{l_}"
        for k in ("ppr", "pprrw", "nncopy"):
            dk = fs - bases[k]; lo_, hi_ = boot_ci(dk); row[f"d_slot_{k}"] = float(dk.mean()); row[f"ci_slot_{k}"] = "[%+.3f, %+.3f]" % (lo_, hi_)
    for k in ("pop", "klar", "pc", "nncopy", "ppr"):
        if k in bases: w, l = wins(rr_f[mask], bases[k]); row[f"W/L_{k}"] = f"{w}/{l}"
    try:
        row["p_wilcoxon_best"] = float(wilcoxon(rr_f[mask], bases[best_k]).pvalue) if n > 10 else np.nan
    except ValueError:
        row["p_wilcoxon_best"] = np.nan
    row["frac_path2"] = float(path2[mask].mean())
    row["frac_c2"] = float((sl[mask] == 1).mean())
    row["frac_lex"] = float(lexleak[mask].mean()); row["frac_pair"] = float(pairleak[mask].mean()); row["frac_alias"] = float(alias[mask].mean())
    return row

rows = [row_for(np.ones(2 * E, bool), "ALL")]
rows.append(row_for(path2, "ALL | answer has 2-hop path"))
rows.append(row_for(~path2, "ALL | NO 2-hop path"))
rows.append(row_for(clean, "ALL | CLEAN (no lex/pair/alias)"))
rows.append(row_for(clean & ~path2, "ALL | CLEAN & no 2-hop"))
for s_ in (2, 1, 0):
    m = sl == s_
    if m.sum() >= 30: rows.append(row_for(m, f"slice c{ {2:1,1:2,0:3}[s_] }"))
for r in range(R):
    for sd in (0, 1):
        m = (qrel == r) & (side == sd)
        if m.sum() < 30: continue
        lab = f"{rel[r]} | {'head?' if sd == 0 else 'tail?'}"
        rows.append(row_for(m, lab))
        for b in ("a<=2", "a3-10", "a>10"):
            mb = m & (bucket == b)
            if mb.sum() >= 30: rows.append(row_for(mb, lab + " | " + b))
        mc = m & clean
        if mc.sum() >= 30 and mc.sum() < m.sum(): rows.append(row_for(mc, lab + " | CLEAN"))
        mp = m & ~path2
        if mp.sum() >= 30 and path2[m].mean() > 0.05: rows.append(row_for(mp, lab + " | no2hop"))
for b in ("a<=2", "a3-10", "a>10"):
    rows.append(row_for(bucket == b, "ALL | " + b))

import csv
cols = list(rows[0].keys())
for r_ in rows:
    for c in r_:
        if c not in cols: cols.append(c)
with open(f"{OUT}/slices_{ds}.csv", "w") as f:
    w = csv.DictWriter(f, cols); w.writeheader(); [w.writerow(r_) for r_ in rows]
np.savez(f"{OUT}/perquery_{ds}.npz", side=side, qrel=qrel, qnode=qnode, anode=anode, sl=sl, adeg=adeg, qdeg=qdeg,
         path2=path2, lexleak=lexleak, pairleak=pairleak, alias=alias, **{f"rk_{k}": np.stack(v) for k, v in M.items()})
def fmt(x): return f"{x:.3f}" if isinstance(x, float) else str(x)
show = ["group", "n", "MRR_flpp", "MRR_flppslot", "MRR_klar", "MRR_pop", "MRR_pc", "MRR_nncopy", "MRR_ppr", "MRR_pprrw", "best_base", "d_vs_best", "ci_lo", "ci_hi",
        "d_slot_vs_best", "slot_ci_lo", "slot_ci_hi", "d_slot_minseed", "W/L_slot_best", "frac_path2", "frac_lex", "frac_pair", "frac_alias"]
print("\t".join(show))
for r_ in rows: print("\t".join(fmt(r_.get(c, "")) for c in show))
