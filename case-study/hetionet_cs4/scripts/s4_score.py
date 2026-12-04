"""Step 4: score every evaluation gene against all 1,524 Hetionet compounds with FL++ and every
pre-registered non-learned baseline, and reduce to per-gene metrics on both answer keys.

usage: s4_score.py REL [LIMIT_GENES]
writes out/scored_<REL>.npz  (per-gene metrics per model per key, top-100 lists, matched-pair counts)
"""
from __future__ import annotations

import sys
import time
from collections import defaultdict

import numpy as np
import scipy.sparse as sp
import torch
from scipy.stats import rankdata

sys.path.insert(0, "/home/anhlq/Documents/2026-ltt/case-study/hetionet_cs4/scripts")
from cs4_common import DATA_DIR, NICHE_DIR, OUT_DIR, SEEDS, get_kg
from dwpc import DWPC, metapaths
from metrics import gene_metrics

REL = sys.argv[1]
LIMIT = int(sys.argv[2]) if len(sys.argv) > 2 else 0
# CS4_TAG selects an answer-key variant: "" = the pre-registered keys.npz, "_post2018" = the CTD
# sensitivity key built by s2b_keys_post2018.py. Nothing else about the scoring changes.
TAG = __import__("os").environ.get("CS4_TAG", "")
torch.set_num_threads(int(__import__("os").environ.get("NT", "12")))
LOG = open(f"{OUT_DIR}/s4{TAG}_{REL}.log", "w")


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.write(s + "\n")
    LOG.flush()


kg = get_kg()
r = kg.rid(REL)
comp = kg.compound_idx()
NC = len(comp)
cpos = {int(c): j for j, c in enumerate(comp)}
keys = np.load(f"{OUT_DIR}/keys{TAG}.npz")

# ---------- answer keys ----------
A_g, A_c = keys[f"{REL}_A_g"], keys[f"{REL}_A_c"]
B_g, B_c = keys[f"{REL}_B_g"], keys[f"{REL}_B_c"]
posA, posB = defaultdict(list), defaultdict(list)
for g, c in zip(A_g.tolist(), A_c.tolist()):
    posA[g].append(cpos[c])
for g, c in zip(B_g.tolist(), B_c.tolist()):
    posB[g].append(cpos[c])
eval_genes = np.array(sorted(set(posA) | set(posB)), np.int64)
if LIMIT:
    eval_genes = eval_genes[:LIMIT]
say(f"{REL}: {len(eval_genes)} eval genes (key A {len(posA)}, key B {len(posB)})")

known = defaultdict(set)   # gene -> compound COLUMN indices, train+valid+test
for h, rr, t in kg.total[kg.total[:, 1] == r].tolist():
    known[t].add(cpos[h])
cdeg = np.zeros(kg.N)
np.add.at(cdeg, kg.train[kg.train[:, 1] == r, 0], 1)
cdeg_c = cdeg[comp]
dec = np.minimum((rankdata(cdeg_c, "average") / (NC + 1) * 10).astype(int), 9)

# ---------- static baseline machinery ----------
tr = kg.train
NM = np.load(f"{DATA_DIR}/fp_name_rich_pubmedbert_768.npy").astype(np.float32)
NM /= np.maximum(np.linalg.norm(NM, axis=1, keepdims=True), 1e-9)
seen = kg.train_degree > 0
seen_idx = np.where(seen)[0]
KNN = 10
NNI, NNS = {}, {}
for s in range(0, len(eval_genes), 2048):
    b = eval_genes[s:s + 2048]
    S = NM[b] @ NM[seen_idx].T
    S[seen_idx[None, :] == b[:, None]] = -np.inf
    ix = np.argpartition(-S, KNN, axis=1)[:, :KNN]
    for i, u in enumerate(b.tolist()):
        NNI[u] = seen_idx[ix[i]]
        NNS[u] = np.maximum(S[i, ix[i]], 0)
e = tr[tr[:, 1] == r]
TR_T = sp.coo_matrix((np.ones(len(e), np.float32), (e[:, 0], e[:, 2])), shape=(kg.N, kg.N)).tocsr()  # comp x gene
TR_H = TR_T.T.tocsr()                                                                                # gene x comp
A = sp.coo_matrix((np.ones(len(tr), np.float32), (tr[:, 0], tr[:, 2])), shape=(kg.N, kg.N)).tocsr()
A = ((A + A.T) > 0).astype(np.float32).tocsr()
dA = np.asarray(A.sum(1)).ravel()
Ac = A.tocoo()


def make_ppr(kind):
    if kind == "ppr":
        rows = np.r_[Ac.row, np.arange(kg.N)]
        cols = np.r_[Ac.col, np.arange(kg.N)]
        dinv = (dA + 1.0) ** -0.5
        vals, K = dinv[rows] * dinv[cols], 10
    else:
        rows, cols = Ac.row, Ac.col
        vals, K = 1.0 / np.maximum(dA[cols], 1), 20
    Op = torch.sparse_coo_tensor(torch.as_tensor(np.stack([rows, cols]), dtype=torch.long),
                                 torch.as_tensor(vals, dtype=torch.float32), (kg.N, kg.N)).coalesce().to_sparse_csr()

    def f(gb):
        x = torch.zeros(kg.N, len(gb))
        x[torch.as_tensor(gb), torch.arange(len(gb))] = 1.0
        z = x.clone()
        for _ in range(K):
            z = 0.85 * (Op @ z) + 0.15 * x
        S = z.t().double().numpy()
        return S[:, comp]
    return f


f_ppr, f_pprrw = make_ppr("ppr"), make_ppr("pprrw")

# gene family tokens (same definition as data_niche/fam_baseline.py)
import json
import re

NJ = json.load(open(f"{DATA_DIR}/fp_names_rich.json"))


def fam_tokens(i):
    p = NJ.get(kg.ents[i], {}).get("profile") or ""
    m = re.search(r"Gene family: ([^.]*)\.", p)
    s = set(x.strip() for x in m.group(1).split(";")) if m else set()
    sym = (NJ.get(kg.ents[i], {}).get("name") or "").split(" (")[0]
    st = re.match(r"[A-Z]+", sym)
    if st and len(st.group(0)) >= 3:
        s.add("stem:" + st.group(0))
    return s


tok2genes = defaultdict(set)
gene_tok = {}
for i in kg.gene_idx().tolist():
    t = fam_tokens(i)
    gene_tok[i] = t
    for x in t:
        tok2genes[x].add(i)

# DWPC + the LR
say("building DWPC operators")
D = DWPC(kg)
MP = metapaths(REL)
mp_names = list(MP)
lr = np.load(f"{OUT_DIR}/lr_{REL}.npz")
lr_w, lr_b, lr_mu, lr_sd = lr["w"], lr["b"], lr["mu"], lr["sd"]
assert list(lr["mp_names"]) == mp_names
gdeg = np.zeros(kg.N)
np.add.at(gdeg, tr[tr[:, 1] == r, 2], 1)

# choose the best single metapath on VALID (never on test)
va = kg.valid[kg.valid[:, 1] == r]
vg, vc = va[:, 2].astype(int), va[:, 0].astype(int)
mp_mrr = {k: [] for k in mp_names}
for s in range(0, len(vg), 512):
    gb = vg[s:s + 512]
    cb = vc[s:s + 512]
    mats = {k: D.paths(gb, MP[k], comp) for k in mp_names}
    for bi in range(len(gb)):
        g, c = int(gb[bi]), cpos[int(cb[bi])]
        cand = np.ones(NC, bool)
        for x in known.get(g, ()):
            cand[x] = False
        cand[c] = True
        for k in mp_names:
            sc = np.where(cand, mats[k][bi], -np.inf)
            tgt = sc[c]
            mp_mrr[k].append(1.0 / (1 + (sc > tgt).sum() + 0.5 * ((sc == tgt).sum() - 1)))
mp_rank = sorted(((np.mean(v), k) for k, v in mp_mrr.items()), reverse=True)
MP_BEST = mp_rank[0][1]
say("valid MRR per metapath: " + ", ".join(f"{k} {m:.3f}" for m, k in mp_rank))
say(f"-> mp_best = {MP_BEST}")

# ---------- FL++ ----------
FL = {}
for sd in SEEDS:
    d = torch.load(f"{NICHE_DIR}/emb_hetionet_s{sd}.pt")
    FL[f"flpp_s{sd}"] = (d["emb"].double().numpy(), d["w"].double().numpy())
say("FL++ seeds loaded: " + ", ".join(FL))

MODELS = (list(FL) + ["pop", "nncopy", "ppr", "pprrw", "ens", "ens3", "text", "famcopy",
                      "mp_best", "mp_coperturb", "rephetio_lr", "crank", "crank_fl"])
res = {k: {m: [] for m in MODELS} for k in ("A", "B")}
gid = {k: {m: [] for m in MODELS} for k in ("A", "B")}
top = {k: {m: [] for m in MODELS} for k in ("A", "B")}
mp_pairs = {k: {m: [] for m in MODELS} for k in ("A", "B")}
rng = np.random.default_rng(12345)
t0 = time.time()
BS = 256
for s0 in range(0, len(eval_genes), BS):
    gb = eval_genes[s0:s0 + BS]
    B = len(gb)
    sc = {}
    for k, (emb, w) in FL.items():
        sc[k] = (emb[gb] * w[r]) @ emb[comp].T
    sc["pop"] = np.tile(cdeg_c, (B, 1))
    rows = np.repeat(np.arange(B), KNN)
    cols = np.concatenate([NNI[int(u)] for u in gb])
    vals = np.concatenate([NNS[int(u)] for u in gb])
    W = sp.csr_matrix((vals, (rows, cols)), shape=(B, kg.N))
    sc["nncopy"] = np.asarray((W @ TR_H).todense())[:, comp].astype(np.float64)
    sc["ppr"] = f_ppr(gb)
    sc["pprrw"] = f_pprrw(gb)
    sc["text"] = (NM[gb] @ NM[comp].T).astype(np.float64)
    fam = np.zeros((B, NC))
    for bi, g in enumerate(gb.tolist()):
        gs = set()
        for x in gene_tok.get(g, ()):
            gs |= tok2genes[x]
        gs.discard(g)
        if gs:
            v = np.zeros(kg.N, np.float32)
            v[list(gs)] = 1.0
            fam[bi] = (TR_T @ v)[comp]
    sc["famcopy"] = fam
    mats = {k: D.paths(gb, MP[k], comp) for k in mp_names}
    sc["mp_best"] = mats[MP_BEST].copy()
    sc["mp_coperturb"] = mats["mp_coperturb"].copy()
    # Sparse scorers leave most compounds at exactly 0, where half-ties would put every one of them at
    # rank ~762. The earlier niche run broke those ties by popularity; keep that, so the baselines are
    # not weakened relative to the number this case study is testing.
    TIE = 1e-7 * (cdeg_c / (cdeg_c.max() + 1.0))
    for k in ("nncopy", "famcopy", "mp_best", "mp_coperturb"):
        sc[k] = sc[k] + TIE
    F = np.stack([np.log1p(mats[k]) for k in mp_names], -1)
    F = np.concatenate([F, np.log1p(np.tile(cdeg_c, (B, 1)))[..., None],
                        np.log1p(np.tile(gdeg[gb][:, None], (1, NC)))[..., None],
                        np.log1p(np.tile(kg.train_degree[gb][:, None], (1, NC)))[..., None]], -1)
    sc["rephetio_lr"] = ((F - lr_mu) / lr_sd) @ lr_w + lr_b
    pcn = {k: rankdata(sc[k], axis=1) / NC for k in ("nncopy", "ppr", "pprrw")}
    sc["ens"] = pcn["nncopy"] + pcn["pprrw"]
    sc["ens3"] = sc["ens"] + pcn["ppr"]
    pc = {k: rankdata(sc[k], axis=1) / NC for k in ("nncopy", "pprrw", "rephetio_lr", "pop")}
    sc["crank"] = sum(pc.values()) / 4.0
    flp = sum(rankdata(sc[k], axis=1) / NC for k in FL) / len(FL)
    sc["crank_fl"] = (sum(pc.values()) + flp) / 5.0

    for bi, g in enumerate(gb.tolist()):
        base = np.ones(NC, bool)
        for x in known.get(g, ()):
            base[x] = False
        for key, pmap in (("A", posA), ("B", posB)):
            if g not in pmap:
                continue
            p = np.array(sorted(set(pmap[g])))
            cand = base.copy()
            if key == "A":
                cand[p] = True       # the held-out answers are candidates again (filtered protocol)
            for m in MODELS:
                mt, tp, mpair = gene_metrics(sc[m][bi], cand, p, dec, rng)
                if mt is None:
                    continue
                res[key][m].append(mt)
                gid[key][m].append(g)
                top[key][m].append(np.pad(tp, (0, 100 - len(tp)), constant_values=-1))
                mp_pairs[key][m].append(mpair)
    if (s0 // BS) % 5 == 0:
        say(f"  {s0 + B}/{len(eval_genes)} genes, {time.time() - t0:.0f}s")

out = {}
fields = ["npos", "ncand", "mrr_pairs", "n_pairs", "mrr_gene", "mrr_pairs_strict",
          "mrr_gene_strict", "first_hit", "p10", "p20", "p100",
          "r100", "hits10_pairs", "hits100_pairs", "ap"]
for key in ("A", "B"):
    for m in MODELS:
        if not res[key][m]:
            continue
        out[f"{key}__{m}__gene"] = np.array(gid[key][m], np.int64)
        for f in fields:
            out[f"{key}__{m}__{f}"] = np.array([x[f] for x in res[key][m]], np.float64)
        out[f"{key}__{m}__top100"] = np.stack(top[key][m]).astype(np.int16)
        out[f"{key}__{m}__mpair"] = np.array(mp_pairs[key][m], np.int64)
out["models"] = np.array(MODELS)
out["mp_best"] = np.array([MP_BEST])
out["mp_valid_mrr"] = np.array([[k, f"{m:.5f}"] for m, k in mp_rank])
out["baserate_B"] = keys[f"{REL}_B_baserate"]
np.savez(f"{OUT_DIR}/scored{TAG}_{REL}.npz", **out)
say(f"wrote {OUT_DIR}/scored{TAG}_{REL}.npz in {time.time() - t0:.0f}s")
LOG.close()
