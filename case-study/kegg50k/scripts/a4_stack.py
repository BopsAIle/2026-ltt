"""A4: DWPC baselines + hybrid ranker (graph + non-learned text + FL++) on the post-2020 KEGG edges.

See case-study/kegg50k/PLAN_A4.md (pre-registration).
usage (from /home/anhlq/Documents/2026-ltt):
  FuseLinker2026/.venv/bin/python case-study/kegg50k/scripts/a4_stack.py --mode dev     # 2-fold valid<->test, Kegg50k only
  FuseLinker2026/.venv/bin/python case-study/kegg50k/scripts/a4_stack.py --mode final   # fit on valid+test, score KEGG 2026 sets

Protocol = score_new_edges.py --typed 1: candidates = nodes of the answer's type, filtered on Kegg50k total + every
edge KEGG knows today for the relation (except the answer), rank = 1 + #greater + 0.5 #equal.
Every feature uses the Kegg50k TRAIN graph only. Baselines with sparse scores (pop, nncopy, ppr*, dwpc) use the
A3 Pop tie-break; FL++ and the stacks do not need one.
"""
import argparse, json, os, sys, time
from collections import defaultdict
import numpy as np, scipy.sparse as sp, torch

ROOT = "/home/anhlq/Documents/2026-ltt"
CS = f"{ROOT}/case-study/kegg50k"
sys.path.insert(0, ROOT)
os.environ.setdefault("DGLBACKEND", "pytorch")
from fuselinker_plus import data as fdata
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import variant as V   # env CS_VARIANT=orig|all|cur

ap = argparse.ArgumentParser()
ap.add_argument("--mode", choices=["dev", "final", "fitsave", "apply"], required=True)
# fitsave (CS_VARIANT=cur|orig): fit every stack on Kegg50k valid+test with train-only models/graph, save weights.
# apply   (CS_VARIANT=all): models/graph = Kegg50k train+valid+test; load those weights, score the KEGG 2026 sets.
ap.add_argument("--wfile", default=f"{CS}/out_all_A4/stack_weights_from_cur.pt")
ap.add_argument("--rels", default="ded,dg")
ap.add_argument("--boot", type=int, default=2000)
ap.add_argument("--l2", type=float, default=1e-2)
a = ap.parse_args()
DEV = torch.device("cuda")
SEEDS = [42, 43, 44]
OUT = V.OUT_A4; os.makedirs(OUT, exist_ok=True)
LOG = open(f"{OUT}/{a.mode}.txt", "w")


def say(*x):
    s = " ".join(str(v) for v in x); print(s, flush=True); LOG.write(s + "\n")


# ------------------------------------------------------------------ graph
kg = fdata.load_kg(V.KG)
E2I = kg.kg.entity2index
I2E = [str(kg.kg.index2entity[i]) for i in range(kg.num_nodes)]
RID = {kg.kg.index2relation[i][1]: i for i in range(kg.num_rels)}
N = kg.num_nodes


def typ(n):
    if n.startswith("HSA:"): return "gene"
    if n.startswith("hsa"): return "path"
    return {"D": "drug", "H": "dis", "N": "net"}.get(n[0], "?")


TYPE = np.array([typ(x) for x in I2E])
tr = np.asarray(kg.train_data, dtype=np.int64)
va = np.asarray(kg.valid_data, dtype=np.int64)
te = np.asarray(kg.test_data, dtype=np.int64)
NES = json.load(open(f"{CS}/data/new_edge_sets.json"))

AB = {"PG": "PATHWAY_GENE", "DTG": "DRUG_TARGET_GENE", "NG": "NETWORK_GENE", "DG": "DISEASE_GENE",
      "DED": "DRUG_EFFICACY_DISEASE", "DP": "DISEASE_PATHWAY", "DTP": "DRUG_TARGET_PATHWAY",
      "NP": "NETWORK_PATHWAY", "DN": "DISEASE_NETWORK"}
# metapaths written head-type -> tail-type of the target relation; (abbrev, 'f'|'r')
MP = {
    "ded": {"dtg_dg": [("DTG", "f"), ("DG", "r")],
            "dtp_dp": [("DTP", "f"), ("DP", "r")],
            "ded_ded_ded": [("DED", "f"), ("DED", "r"), ("DED", "f")],
            "dtg_dtg_ded": [("DTG", "f"), ("DTG", "r"), ("DED", "f")],
            "dtp_dtp_ded": [("DTP", "f"), ("DTP", "r"), ("DED", "f")],
            "ded_dg_dg": [("DED", "f"), ("DG", "f"), ("DG", "r")],
            "ded_dp_dp": [("DED", "f"), ("DP", "f"), ("DP", "r")],
            "dtg_pg_dp": [("DTG", "f"), ("PG", "r"), ("DP", "r")],
            "dtg_ng_dn": [("DTG", "f"), ("NG", "r"), ("DN", "r")]},
    "dg": {"dp_pg": [("DP", "f"), ("PG", "f")],
           "dn_ng": [("DN", "f"), ("NG", "f")],
           "ded_dtg": [("DED", "r"), ("DTG", "f")],
           "dg_pg_pg": [("DG", "f"), ("PG", "r"), ("PG", "f")],
           "dg_ng_ng": [("DG", "f"), ("NG", "r"), ("NG", "f")],
           "dg_dg_dg": [("DG", "f"), ("DG", "r"), ("DG", "f")],
           "dg_dtg_dtg": [("DG", "f"), ("DTG", "r"), ("DTG", "f")],
           "ded_dtp_pg": [("DED", "r"), ("DTP", "f"), ("PG", "f")],
           "dp_dp_dg": [("DP", "f"), ("DP", "r"), ("DG", "f")]},
}
REL = {"ded": "DRUG_EFFICACY_DISEASE", "dg": "DISEASE_GENE"}
HT = {"ded": ("drug", "dis"), "dg": ("dis", "gene")}


def damped(A):
    A = A.tocsr().astype(np.float64)
    do, di = np.asarray(A.sum(1)).ravel(), np.asarray(A.sum(0)).ravel()
    return (sp.diags(np.where(do > 0, do ** -0.4, 0.)) @ A @ sp.diags(np.where(di > 0, di ** -0.4, 0.))).tocsr()


WD = {}
for ab, name in AB.items():
    e = tr[tr[:, 1] == RID[name]]
    A = sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 2])), shape=(N, N)).tocsr()
    WD[(ab, "f")] = damped(A); WD[(ab, "r")] = damped(A.T.tocsr())

# undirected binary train graph (PPR) and slot counts (pop)
A = sp.coo_matrix((np.ones(len(tr)), (tr[:, 0], tr[:, 2])), shape=(N, N)).tocsr(); A = ((A + A.T) > 0).astype(np.float32).tocsr()
dA = np.asarray(A.sum(1)).ravel()
cnt = np.zeros((2, kg.num_rels, N)); np.add.at(cnt[0], (tr[:, 1], tr[:, 0]), 1); np.add.at(cnt[1], (tr[:, 1], tr[:, 2]), 1)
Ac = A.tocoo()


def make_op(kind):
    if kind == "ppr":
        rows = np.r_[Ac.row, np.arange(N)]; cols = np.r_[Ac.col, np.arange(N)]
        dinv = (dA + 1.0) ** -0.5; vals, K = dinv[rows] * dinv[cols], 10
    else:
        rows, cols = Ac.row, Ac.col; vals, K = 1.0 / np.maximum(dA[cols], 1), 20
    Op = torch.sparse_coo_tensor(torch.as_tensor(np.stack([rows, cols]), dtype=torch.long),
                                 torch.as_tensor(vals, dtype=torch.float32), (N, N)).coalesce().to(DEV)
    return Op, K


OPS = {k: make_op(k) for k in ("ppr", "pprrw")}


def ppr(kind, q):
    Op, K = OPS[kind]
    qt = torch.as_tensor(q, device=DEV)
    x = torch.zeros(N, len(q), device=DEV); x[qt, torch.arange(len(q), device=DEV)] = 1.0
    z = x.clone()
    for _ in range(K): z = 0.85 * torch.sparse.mm(Op, z) + 0.15 * x
    return z.t()   # [B, N]


NM = np.load(f"{kg.data_dir}/fp_name_rich_pubmedbert_768.npy").astype(np.float32)
NM /= np.maximum(np.linalg.norm(NM, axis=1, keepdims=True), 1e-9)
NMt = torch.as_tensor(NM, device=DEV)
FL = {}
if V.VARIANT == "v2":   # FL++ v2: full-model scores (decoder + Stage-3 structural blend), scripts/flv2.py
    from flv2 import V2Scorer
    for sd in SEEDS: FL[sd] = V2Scorer(sd, kg, DEV)
else:
    for sd in SEEDS:
        d = torch.load(f"{V.EMB}/kegg50k__flpp_s{sd}_emb.pt", map_location=DEV)
        FL[sd] = (d["emb"].float(), d["w"].float())
# KLaR (control for "any learned text-KG embedding"): same loading as score_new_edges.py
sys.path.insert(0, f"{ROOT}/klar")
from klar.model.klar_net import KLaRLightningModule
_pro = V.KLAR_PRO
_tp, _ap = torch.load(f"{_pro}/train_triples.pt"), torch.load(f"{_pro}/all_true_triples.pt")
_temb = torch.load(f"{_pro}/text_emb_pubmedbert.pt")
_nrel = sum(1 for l in open(f"{_pro}/relation2id.txt") if l.strip())
KL = {}
for sd in SEEDS:
    mm = KLaRLightningModule(num_entities=N, num_relations=_nrel, text_embeddings=_temb, train_triples=_tp, all_true_triples=_ap).to(DEV)
    st = torch.load(V.KLAR_CKPT.format(sd=sd), map_location=DEV)
    for k in ("edge_src", "edge_dst", "edge_rel", "segment_ids"):
        if k in st and hasattr(mm, k): st[k] = getattr(mm, k)
    mm.load_state_dict(st); mm.eval()
    KL[sd] = (mm, torch.load(f"{V.EMB}/kegg50k__klar_s{sd}_z.pt", map_location=DEV)["z"])


def known_index(rname):
    r = RID[rname]
    kt, kh = defaultdict(set), defaultdict(set)
    for h, rr, t in np.asarray(kg.total_data).tolist():
        if rr == r: kt[h].add(t); kh[t].add(h)
    for lst in NES[rname].values():
        for x in lst:
            if x[0] in E2I and x[1] in E2I: kt[E2I[x[0]]].add(E2I[x[1]]); kh[E2I[x[1]]].add(E2I[x[0]])
    return kt, kh


# ------------------------------------------------------------------ features
class Rel:
    def __init__(self, key):
        self.key, self.rname = key, REL[key]; self.r = RID[self.rname]
        ht, tt = HT[key]
        self.hn, self.tn = np.where(TYPE == ht)[0], np.where(TYPE == tt)[0]
        self.hpos = {int(n): i for i, n in enumerate(self.hn)}; self.tpos = {int(n): i for i, n in enumerate(self.tn)}
        self.kt, self.kh = known_index(self.rname)
        self.mp = {}
        for name, path in MP[key].items():
            X = sp.csr_matrix((np.ones(len(self.hn)), (np.arange(len(self.hn)), self.hn)), shape=(len(self.hn), N))
            for st in path: X = X @ WD[st]
            M = np.asarray(X[:, self.tn].todense(), dtype=np.float32)
            nz = M[M > 0]; s = nz.mean() if len(nz) else 1.0
            self.mp[name] = torch.as_tensor(np.log1p(M / s), device=DEV)
        rr = tr[:, 1] == self.r
        self.TRT = sp.csr_matrix((np.ones(rr.sum(), np.float32), (tr[rr, 0], tr[rr, 2])), shape=(N, N))
        self.TRH = self.TRT.T.tocsr()
        say(f"[{key}] heads {len(self.hn)} tails {len(self.tn)}; metapath nnz%: " +
            ", ".join(f"{k} {(v > 0).float().mean().item() * 100:.1f}" for k, v in self.mp.items()))

    def names(self):
        return ["pop", "deg", "ppr", "pprrw"] + [f"dwpc_{k}" for k in MP[self.key]] + ["nncopy", "nn_ind"] + [f"flpp_s{s}" for s in SEEDS] + [f"klar_s{s}" for s in SEEDS] + ["ppr_raw", "pprrw_raw"]

    def feats(self, side, trip):
        """trip [B,3] node ids. side 1 = predict tail (query = head). -> X [B, C, F], ans_pos [B], filt [B, C]"""
        q = trip[:, 0] if side == 1 else trip[:, 2]
        ans = trip[:, 2] if side == 1 else trip[:, 0]
        cand = self.tn if side == 1 else self.hn
        cpos = self.tpos if side == 1 else self.hpos
        B, C = len(q), len(cand)
        ct = torch.as_tensor(cand, device=DEV)
        cols = []
        cols.append(torch.log1p(torch.as_tensor(cnt[side, self.r, cand], device=DEV, dtype=torch.float32)).expand(B, C))
        cols.append(torch.log1p(torch.as_tensor(dA[cand], device=DEV, dtype=torch.float32)).expand(B, C))
        raw = []
        for k in ("ppr", "pprrw"):
            P0 = ppr(k, q)[:, ct]; raw.append(P0)
            P = torch.log(P0 + 1e-9)
            cols.append((P - P.mean(1, keepdim=True)) / (P.std(1, keepdim=True) + 1e-6))
        qp = (self.hpos if side == 1 else self.tpos)
        qi = torch.as_tensor([qp[int(x)] for x in q], device=DEV)
        for k, M in self.mp.items():
            cols.append(M[qi] if side == 1 else M[:, qi].t())
        # nncopy (A3 definition: 10 name-nearest nodes, cosine-weighted copy of their r-edges)
        S = (NMt[torch.as_tensor(q, device=DEV)] @ NMt.t()).cpu().numpy(); S[np.arange(B), q] = -np.inf
        idx = np.argpartition(-S, 10, axis=1)[:, :10]; sims = np.take_along_axis(S, idx, 1)
        W = sp.csr_matrix((np.maximum(sims, 0).ravel(), (np.repeat(np.arange(B), 10), idx.ravel())), shape=(B, N))
        nn = torch.as_tensor((W @ (self.TRT if side == 1 else self.TRH))[:, cand].toarray(), device=DEV, dtype=torch.float32)
        cols.append(torch.log1p(nn)); cols.append((nn > 0).float())
        for sd in SEEDS:
            if V.VARIANT == "v2":
                f = FL[sd].score(side, trip)[:, ct].float()
            else:
                emb, w = FL[sd]
                f = (emb[torch.as_tensor(q, device=DEV)] * w[self.r]) @ emb[ct].t()
            cols.append((f - f.mean(1, keepdim=True)) / (f.std(1, keepdim=True) + 1e-6))
        qt_, rt_ = torch.as_tensor(q, device=DEV), torch.full((B,), self.r, device=DEV, dtype=torch.long)
        for sd in SEEDS:
            mm, z = KL[sd]
            with torch.no_grad():
                f = (mm.decoder.score_all_tails(z, qt_, rt_) if side == 1 else mm.decoder.score_all_heads(z, rt_, qt_))[:, ct].float()
            cols.append((f - f.mean(1, keepdim=True)) / (f.std(1, keepdim=True) + 1e-6))
        cols += raw   # ppr_raw, pprrw_raw: only for the single-baseline ranks (exact A3 reproduction)
        X = torch.stack(cols, -1)
        ans_pos = torch.as_tensor([cpos[int(x)] for x in ans], device=DEV)
        filt = torch.zeros(B, C, dtype=torch.bool, device=DEV)
        for i in range(B):
            kn = self.kt[int(q[i])] if side == 1 else self.kh[int(q[i])]
            kp = [cpos[k] for k in kn if k != ans[i] and k in cpos]
            if kp: filt[i, kp] = True
        return X, ans_pos, filt

    def build(self, side, trip, bs=128):
        Xs, Ps, Fs = [], [], []
        for s in range(0, len(trip), bs):
            X, p, f = self.feats(side, trip[s:s + bs]); Xs.append(X); Ps.append(p); Fs.append(f)
        return torch.cat(Xs), torch.cat(Ps), torch.cat(Fs)


# ------------------------------------------------------------------ ranking / fitting
def rank(s, ans, filt, tb=None):
    s = s.double().masked_fill(filt, float("-inf"))
    ar = torch.arange(len(s), device=DEV); t = s[ar, ans]
    if tb is None:
        gt = (s > t[:, None]).sum(1); eq = (s == t[:, None]).sum(1) - 1
    else:
        pt = tb[ar, ans]; same = s == t[:, None]
        gt = (s > t[:, None]).sum(1) + (same & (tb > pt[:, None])).sum(1)
        eq = (same & (tb == pt[:, None])).sum(1) - 1
    return (1 + gt + 0.5 * eq).cpu().numpy()


def fit(X, ans, filt, cols):
    Z = X[..., cols]
    m = ~filt
    mu = Z[m].mean(0); sd = Z[m].std(0) + 1e-6
    Zs = (Z - mu) / sd
    w = torch.zeros(len(cols), device=DEV, requires_grad=True)
    opt = torch.optim.LBFGS([w], lr=1, max_iter=200, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        lg = (Zs @ w).masked_fill(filt, float("-inf"))
        loss = torch.nn.functional.cross_entropy(lg, ans) + a.l2 * (w ** 2).sum()
        loss.backward(); return loss
    opt.step(closure)
    return (mu, sd, w.detach())


def apply(model, X, cols):
    mu, sd, w = model
    return ((X[..., cols] - mu) / sd) @ w


def evaluate(R, Xtr, ptr, ftr, Xev, pev, fev, names, pre=None):
    """returns dict model -> ranks on eval; R provides names. Stacks fit on (Xtr, ptr, ftr),
    or taken from `pre` (dict name -> (mu, sd, w)) when given (mode apply)."""
    fit_ = (lambda X, p, f, cols, nm: pre[nm]) if pre is not None else (lambda X, p, f, cols, nm: fit(X, p, f, cols))
    ix = {n: i for i, n in enumerate(names)}
    G = [ix[n] for n in names if not n.startswith(("nn", "flpp", "klar")) and not n.endswith("_raw")]
    T = [ix["nncopy"], ix["nn_ind"]]
    tb = Xev[..., ix["pop"]]
    out = {}
    for n in ["pop", "ppr", "pprrw", "nncopy"] + [n for n in names if n.startswith("dwpc_")]:
        src = n + "_raw" if n in ("ppr", "pprrw") else n
        out[n] = rank(Xev[..., ix[src]], pev, fev, None if n == "pop" else tb)
    for sd in SEEDS:
        out[f"flpp_s{sd}"] = rank(Xev[..., ix[f"flpp_s{sd}"]], pev, fev)
        out[f"klar_s{sd}"] = rank(Xev[..., ix[f"klar_s{sd}"]], pev, fev)
    W = {}
    for nm, cols in (("S0", G), ("S1", G + T)):
        W[nm] = fit_(Xtr, ptr, ftr, cols, nm); out[nm] = rank(apply(W[nm], Xev, cols), pev, fev)
    for sd in SEEDS:
        cols = G + T + [ix[f"flpp_s{sd}"]]
        W[f"S2_s{sd}"] = fit_(Xtr, ptr, ftr, cols, f"S2_s{sd}"); out[f"S2_s{sd}"] = rank(apply(W[f"S2_s{sd}"], Xev, cols), pev, fev)
        cols = G + T + [ix[f"klar_s{sd}"]]   # control: S1 + KLaR instead of FL++
        W[f"SK_s{sd}"] = fit_(Xtr, ptr, ftr, cols, f"SK_s{sd}"); out[f"SK_s{sd}"] = rank(apply(W[f"SK_s{sd}"], Xev, cols), pev, fev)
        # FL++ + PPR-rw only (smallest hybrid)
        cols = [ix["pprrw"], ix[f"flpp_s{sd}"]]
        W[f"Fp_s{sd}"] = fit_(Xtr, ptr, ftr, cols, f"Fp_s{sd}"); out[f"Fp_s{sd}"] = rank(apply(W[f"Fp_s{sd}"], Xev, cols), pev, fev)
    return out, W


def rr(res, k):
    ks = [x for x in res if x == k or x.startswith(k + "_s")]
    return np.mean([1 / res[x] for x in ks], 0)


def fams(res):
    return sorted({k.rsplit("_s", 1)[0] if k.rsplit("_s", 1)[-1].isdigit() else k for k in res})


def boot(d, groups, rng):
    bs = [d[np.concatenate([groups[j] for j in rng.integers(0, len(groups), len(groups))])].mean() for _ in range(a.boot)]
    return np.percentile(bs, [2.5, 97.5])


def report(title, res, qn, rng, best_dwpc=None):
    groups = defaultdict(list)
    for i, q in enumerate(qn): groups[int(q)].append(i)
    G = list(groups.values())
    say(f"\n== {title}  n={len(qn)} queries={len(G)}")
    F = fams(res)
    for k in sorted(F, key=lambda k: -rr(res, k).mean()):
        x = rr(res, k); say(f"  {k:16s} MRR {x.mean():.4f}  H@10 {np.mean(1 / x <= 10):.3f}")
    singles = [k for k in F if not k.startswith(("S0", "S1", "S2", "Fp", "SK"))]
    bs = max([k for k in singles if k != "flpp"], key=lambda k: rr(res, k).mean())
    cmp = [("S2", "S1"), ("S2", "flpp"), ("S2", bs), ("flpp", bs), ("S1", "flpp"), ("Fp", "flpp"), ("S2", "SK"), ("SK", "S1")]
    if best_dwpc: cmp.append(("flpp", best_dwpc))
    rows = {}
    for x, y in cmp:
        d = rr(res, x) - rr(res, y); lo, hi = boot(d, G, rng)
        say(f"  {x:4s} - {y:16s} = {d.mean():+.4f} [{lo:+.4f}, {hi:+.4f}]  W/L {(d > 0).sum()}/{(d < 0).sum()}")
        rows[(x, y)] = (d.mean(), lo, hi)
    ws = [(1 / res[f"S2_s{s}"] - rr(res, "S1")).mean() for s in SEEDS]
    say(f"  S2 - S1 per seed: " + " ".join(f"{v:+.4f}" for v in ws))
    return rows, bs


# ------------------------------------------------------------------ main
rng = np.random.default_rng(0)
t0 = time.time()
SAVED = torch.load(a.wfile, map_location=DEV) if a.mode == "apply" else {}
say(f"variant={V.VARIANT} mode={a.mode} kg={kg.data_dir} train={len(tr)}")
for key in a.rels.split(","):
    R = Rel(key); names = R.names()
    va_r, te_r = va[va[:, 1] == R.r], te[te[:, 1] == R.r]
    for side in (1, 0):
        dirn = {("ded", 1): "drug->?disease", ("ded", 0): "disease->?drug",
                ("dg", 1): "disease->?gene", ("dg", 0): "gene->?disease"}[(key, side)]
        if a.mode != "apply":
            Xv, pv, fv = R.build(side, va_r); Xt, pt, ft = R.build(side, te_r)
        qcol = 0 if side == 1 else 2
        if a.mode == "dev":
            o1, W1 = evaluate(R, Xv, pv, fv, Xt, pt, ft, names)   # fit valid -> eval test
            o2, _ = evaluate(R, Xt, pt, ft, Xv, pv, fv, names)    # fit test  -> eval valid
            res = {k: np.r_[o1[k], o2[k]] for k in o1}
            report(f"DEV {key} {dirn} (2-fold valid<->test)", res, np.r_[te_r[:, qcol], va_r[:, qcol]], rng)
            ix = {n: i for i, n in enumerate(names)}
            say("  S2_s42 weights (fit on valid, standardised): " +
                ", ".join(f"{names[c]} {w:+.2f}" for c, w in zip([ix[n] for n in names if not n.startswith(('nn', 'flpp', 'klar')) and not n.endswith('_raw')] + [ix['nncopy'], ix['nn_ind'], ix['flpp_s42']], W1["S2_s42"][2].tolist())))
            continue
        # final: pick DWPC-best on valid+test, fit stacks on valid+test, score the KEGG 2026 sets
        ix = {n: i for i, n in enumerate(names)}
        if a.mode == "apply":
            pre, best_dwpc = SAVED[(key, side)]["W"], SAVED[(key, side)]["best_dwpc"]
            Xf = pf = ff = None
            say(f"\n[{key} {dirn}] weights + DWPC-best ({best_dwpc}) loaded from {a.wfile}")
        else:
            pre = None
            Xf, pf, ff = torch.cat([Xv, Xt]), torch.cat([pv, pt]), torch.cat([fv, ft])
            tbf = Xf[..., ix["pop"]]
            dw = {n: (1 / rank(Xf[..., ix[n]], pf, ff, tbf)).mean() for n in names if n.startswith("dwpc_")}
            best_dwpc = max(dw, key=dw.get)
            say(f"\n[{key} {dirn}] DWPC on Kegg50k valid+test: " + ", ".join(f"{k[5:]} {v:.3f}" for k, v in sorted(dw.items(), key=lambda x: -x[1])) + f"  -> best {best_dwpc}")
        if a.mode == "fitsave":
            _, Wfit = evaluate(R, Xf, pf, ff, Xf[:1], pf[:1], ff[:1], names)
            SAVED[(key, side)] = {"best_dwpc": best_dwpc, "W": Wfit}
            continue
        sets = {"ded": [("ded_clean", json.load(open(f"{CS}/data/ded_strict_clean.json"))),
                        ("ded_strict", NES["DRUG_EFFICACY_DISEASE"]["strict_post2020"])],
                "dg": [("dg_strict", NES["DISEASE_GENE"]["strict_post2020"]),
                       ("dg_dated>=2019", [x for x in json.load(open(f"{CS}/data/dg_strict_dated.json")) if x[2] >= 2019])]}[key]
        for sname, raw in sets:
            raw = [x for x in raw if x[0] in E2I and x[1] in E2I]
            trip = np.array([[E2I[x[0]], R.r, E2I[x[1]]] for x in raw], dtype=np.int64)
            Xe, pe, fe = R.build(side, trip)
            res, W = evaluate(R, Xf, pf, ff, Xe, pe, fe, names, pre)
            # degree-matched AUROC: one negative per positive from the same candidate-degree decile
            cand = R.tn if side == 1 else R.hn
            dec = np.searchsorted(np.quantile(dA[cand], np.linspace(0, 1, 11)[1:-1]), dA[cand], side="right")
            pe_np, fe_np = pe.cpu().numpy(), fe.cpu().numpy(); r2 = np.random.default_rng(1); neg = np.empty(len(pe_np), int)
            for i, p in enumerate(pe_np):
                pool = np.where((dec == dec[p]) & ~fe_np[i]); pool = pool[0][pool[0] != p]; neg[i] = r2.choice(pool)
            res_auc = {}
            stacks = {"S1": None}
            ixs = {n: i for i, n in enumerate(names)}
            ar = np.arange(len(pe_np))
            for k in ["pop", "ppr_raw", "pprrw_raw", "nncopy", best_dwpc] + [f"flpp_s{s}" for s in SEEDS]:
                v = Xe[..., ixs[k]].cpu().numpy(); res_auc[k] = np.mean((v[ar, pe_np] > v[ar, neg]) + 0.5 * (v[ar, pe_np] == v[ar, neg]))
            G_ = [ixs[n] for n in names if not n.startswith(("nn", "flpp", "klar")) and not n.endswith("_raw")]; T_ = [ixs["nncopy"], ixs["nn_ind"]]
            for nm, cols in [("S1", G_ + T_)] + [(f"S2_s{s}", G_ + T_ + [ixs[f'flpp_s{s}']]) for s in SEEDS]:
                v = apply(W[nm], Xe, cols).cpu().numpy(); res_auc[nm] = np.mean((v[ar, pe_np] > v[ar, neg]) + 0.5 * (v[ar, pe_np] == v[ar, neg]))
            qn = trip[:, 0] if side == 1 else trip[:, 2]
            rows, bsn = report(f"FINAL {sname} {dirn} typed=1", res, qn, rng, best_dwpc)
            say("  deg-matched AUROC: " + ", ".join(f"{k} {v:.3f}" for k, v in res_auc.items()))
            np.savez(f"{OUT}/{sname}__side{side}.npz", triples=trip, **res)
if a.mode == "fitsave":
    os.makedirs(os.path.dirname(a.wfile), exist_ok=True); torch.save(SAVED, a.wfile); say(f"saved stack weights -> {a.wfile}")
say(f"\ndone in {time.time() - t0:.0f}s")
