"""Case study B rerun on PrimeKG (c4 50k test subset, seed 42 only): drug_protein and indication, both
directions, FL++ vs PC / PPR / PPR-rw / Pop / KLaR.

Protocol = scripts/mine.py "slot" protocol: candidates = nodes that fill slot (r, side) in train, + answer;
filtered against train+valid+test; structural baselines use an exact lexicographic Pop tie-break.
FL++ is reported twice: untyped (the case-study #1 rank file) and re-ranked under the same slot protocol
(flppslot, from cache/flpp_pubmedbert.pt), so the fair comparison is flppslot vs the baselines.
LEX-CLEAN = neither node's core name appears in the other's profile (as primekg_check.py).
usage (from /home/anhlq/Documents/2026-ltt): FuseLinker2026/.venv/bin/python case-study/caseB/scripts/primekg_ppr.py
"""
import sys, re, json, numpy as np, scipy.sparse as sp, torch
sys.path.insert(0, "/home/anhlq/Documents/2026-ltt/case-study/primekg/scripts")
import cs1_common as C
from collections import defaultdict

kg = C.get_kg(); te = np.asarray(kg.test_data); tr = np.asarray(kg.train_data); N = kg.num_nodes
DEV = C.DEV
R = C.RANKS; q = np.load(f"{R}/_queries.npz"); tidx, side = q["tidx"], q["side"]
sub = np.isin(tidx, kg.test_sub_idx)
fl = np.load(f"{R}/flpp_pubmedbert.npz")["full"]; po = np.load(f"{R}/pop.npz")["full"]; kl = np.load(f"{R}/klar_pubmedbert.npz")["full"]
names = json.load(open(f"{kg.data_dir}/fp_names_rich.json"))
prof = lambda i: ((names[kg.ent[i]].get("profile") or "") + " " + kg.names[i]).lower()
def core(i):
    c = kg.names[i].split(" (")[0].strip().lower(); return c if len(c) >= 3 else ""
def lex(c, t): return bool(c) and re.search(r"(?<![a-z0-9])" + re.escape(c) + r"(?![a-z0-9])", t) is not None

und = np.r_[tr[:, [0, 2]], tr[:, [2, 0]]]
A = sp.csr_matrix((np.ones(len(und), np.float32), (und[:, 0], und[:, 1])), shape=(N, N)); A.data[:] = 1
A = A.tocsr(); A.sum_duplicates(); A.data[:] = 1
dA = np.asarray(A.sum(1)).ravel()
cnt = np.zeros((2, kg.num_rels, N)); np.add.at(cnt[0], (tr[:, 1], tr[:, 0]), 1); np.add.at(cnt[1], (tr[:, 1], tr[:, 2]), 1)
CNT = torch.as_tensor(cnt, device=DEV)
tails, heads = kg.known
Ac = A.tocoo()


def ppr_op(kind):
    if kind == "ppr":
        rows = np.r_[Ac.row, np.arange(N)]; cols = np.r_[Ac.col, np.arange(N)]
        dinv = (dA + 1.0) ** -0.5; vals, K = dinv[rows] * dinv[cols], 10
    else:
        rows, cols = Ac.row, Ac.col; vals, K = 1.0 / np.maximum(dA[cols], 1), 20
    return torch.sparse_coo_tensor(torch.as_tensor(np.stack([rows, cols]), dtype=torch.long),
                                   torch.as_tensor(vals, dtype=torch.float32), (N, N)).coalesce().to(DEV), K


OPS = {k: ppr_op(k) for k in ("ppr", "pprrw")}
emb, w, _ = C.load_flpp("pubmedbert")


def scores(kind, qn, r):
    qt = torch.as_tensor(qn, device=DEV)
    if kind in ("ppr", "pprrw"):
        Op, K = OPS[kind]
        x = torch.zeros(N, len(qn), device=DEV); x[qt, torch.arange(len(qn), device=DEV)] = 1.0; z = x.clone()
        for _ in range(K): z = 0.85 * torch.sparse.mm(Op, z) + 0.15 * x
        S = z.t().double(); S[torch.arange(len(qn), device=DEV), qt] = 0.0; return S
    if kind == "pc":
        M2 = (A[qn] @ A).toarray().astype(np.float64); M2[np.arange(len(qn)), qn] = 0; return torch.as_tensor(M2, device=DEV)
    if kind == "flppslot":
        return ((emb[qt] * w[r]) @ emb.T).double()


def slot_rank(kind, rows, r, sd, tiebreak):
    out = np.empty(len(rows))
    for j0 in range(0, len(rows), 256):
        b = rows[j0:j0 + 256]; T = te[tidx[b]]; n = len(b); ar = torch.arange(n, device=DEV)
        qn = T[:, 2] if sd == 0 else T[:, 0]; an = T[:, 0] if sd == 0 else T[:, 2]
        s = scores(kind, qn, r); at = torch.as_tensor(an, device=DEV)
        pop = CNT[sd][r][None, :].expand(n, N)
        tg = s[ar, at].clone(); pt = pop[ar, at]
        s[pop <= 0] = float("-inf")
        for i, (h, rr, t) in enumerate(T.tolist()):
            kn = heads.get((rr, t), ()) if sd == 0 else tails.get((h, rr), ())
            kn = [k for k in kn if k != an[i]]
            if kn: s[i, kn] = float("-inf")
        s[ar, at] = tg
        if tiebreak:
            same = s == tg[:, None]
            gt = (s > tg[:, None]).sum(1) + (same & (pop > pt[:, None])).sum(1); eq = (same & (pop == pt[:, None])).sum(1) - 1
        else:
            gt = (s > tg[:, None]).sum(1); eq = (s == tg[:, None]).sum(1) - 1
        out[j0:j0 + n] = (1 + gt + 0.5 * eq).cpu().numpy()
    return out


rng = np.random.default_rng(0)
res = {}
for rn in ("drug_protein", "indication"):
    r = kg.rel_names.index(rn)
    for sd, lab in ((1, "tail?"), (0, "head?")):
        rows = np.where(sub & (te[tidx, 1] == r) & (side == sd))[0]
        T = te[tidx[rows]]; qn = T[:, 2] if sd == 0 else T[:, 0]; an = T[:, 0] if sd == 0 else T[:, 2]
        lx = np.array([lex(core(a), prof(qq)) or lex(core(qq), prof(a)) for qq, a in zip(qn, an)])
        RK = {"flpp": fl[rows], "klar": kl[rows], "pop": po[rows]}
        for k in ("pc", "ppr", "pprrw"): RK[k] = slot_rank(k, rows, r, sd, True)
        RK["flppslot"] = slot_rank("flppslot", rows, r, sd, False)
        res[f"{rn}|{lab}"] = dict(rows=rows, lex=lx, qn=qn, **RK)
        for cl_lab, m in (("ALL", np.ones(len(rows), bool)), ("LEX-CLEAN", ~lx)):
            rr = {k: 1 / v[m] for k, v in RK.items()}
            bases = ("klar", "pop", "pc", "ppr", "pprrw"); best = max(bases, key=lambda k: rr[k].mean())
            g = defaultdict(list)
            for i, x in enumerate(qn[m]): g[x].append(i)
            G = list(g.values())
            def ci(d):
                bs = [d[np.concatenate([G[j] for j in rng.integers(0, len(G), len(G))])].mean() for _ in range(2000)]
                return np.percentile(bs, [2.5, 97.5])
            d = rr["flppslot"] - rr[best]; lo, hi = ci(d)
            print(f"{rn} {lab} {cl_lab} n={m.sum()} | FL++ {rr['flpp'].mean():.3f} FL++slot {rr['flppslot'].mean():.3f} KLaR {rr['klar'].mean():.3f} "
                  f"Pop {rr['pop'].mean():.3f} PC {rr['pc'].mean():.3f} PPR {rr['ppr'].mean():.3f} PPRrw {rr['pprrw'].mean():.3f} "
                  f"| best={best}: FL++slot-best {d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}] W/L {(d > 0).sum()}/{(d < 0).sum()}", flush=True)
np.savez("/home/anhlq/Documents/2026-ltt/case-study/caseB/out/primekg_ppr_ranks.npz",
         **{f"{k}__{kk}": v for k, dct in res.items() for kk, v in dct.items()})
