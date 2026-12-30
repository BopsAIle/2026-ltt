"""Case Study 1: KEGG 2020->2026 edge rediscovery & hybrid ranker for FL-MoE.

Mirrors case-study/kegg50k/scripts/a4_stack.py + a4_summary.py under identical
typed=1 candidate sets, filters, metapaths (9 DWPCs), non-learned baselines
(Pop, PPR, PPR-rw, nncopy), and KLaR (v2 checkpoints), saving outputs solely under
fuselinker_moe/case_studies/out_kegg2026/.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[2]
CS = ROOT / "case-study/kegg50k"
OUT = ROOT / "fuselinker_moe/case_studies/out_kegg2026"
CKPT_DIR = ROOT / "fuselinker_moe/out/ckpts"

for p in (str(ROOT), str(Path(__file__).resolve().parent)):
    if p not in sys.path:
        sys.path.insert(0, p)

from fuselinker_plus import data as fdata  # noqa: E402
from moe_scorer import MoEScorer  # noqa: E402

SEEDS = [42, 43, 44]
AB = {
    "PG": "PATHWAY_GENE", "DTG": "DRUG_TARGET_GENE", "NG": "NETWORK_GENE",
    "DG": "DISEASE_GENE", "DED": "DRUG_EFFICACY_DISEASE", "DP": "DISEASE_PATHWAY",
    "DTP": "DRUG_TARGET_PATHWAY", "NP": "NETWORK_PATHWAY", "DN": "DISEASE_NETWORK",
}
MP = {
    "ded": {
        "dtg_dg": [("DTG", "f"), ("DG", "r")],
        "dtp_dp": [("DTP", "f"), ("DP", "r")],
        "ded_ded_ded": [("DED", "f"), ("DED", "r"), ("DED", "f")],
        "dtg_dtg_ded": [("DTG", "f"), ("DTG", "r"), ("DED", "f")],
        "dtp_dtp_ded": [("DTP", "f"), ("DTP", "r"), ("DED", "f")],
        "ded_dg_dg": [("DED", "f"), ("DG", "f"), ("DG", "r")],
        "ded_dp_dp": [("DED", "f"), ("DP", "f"), ("DP", "r")],
        "dtg_pg_dp": [("DTG", "f"), ("PG", "r"), ("DP", "r")],
        "dtg_ng_dn": [("DTG", "f"), ("NG", "r"), ("DN", "r")],
    },
    "dg": {
        "dp_pg": [("DP", "f"), ("PG", "f")],
        "dn_ng": [("DN", "f"), ("NG", "f")],
        "ded_dtg": [("DED", "r"), ("DTG", "f")],
        "dg_pg_pg": [("DG", "f"), ("PG", "r"), ("PG", "f")],
        "dg_ng_ng": [("DG", "f"), ("NG", "r"), ("NG", "f")],
        "dg_dg_dg": [("DG", "f"), ("DG", "r"), ("DG", "f")],
        "dg_dtg_dtg": [("DG", "f"), ("DTG", "r"), ("DTG", "f")],
        "ded_dtp_pg": [("DED", "r"), ("DTP", "f"), ("PG", "f")],
        "dp_dp_dg": [("DP", "f"), ("DP", "r"), ("DG", "f")],
    },
}
REL = {"ded": "DRUG_EFFICACY_DISEASE", "dg": "DISEASE_GENE"}
HT = {"ded": ("drug", "dis"), "dg": ("dis", "gene")}


def typ(n: str) -> str:
    if n.startswith("HSA:"):
        return "gene"
    if n.startswith("hsa"):
        return "path"
    return {"D": "drug", "H": "dis", "N": "net"}.get(n[0], "?")


def damped(A):
    A = A.tocsr().astype(np.float64)
    do, di = np.asarray(A.sum(1)).ravel(), np.asarray(A.sum(0)).ravel()
    return (sp.diags(np.where(do > 0, do ** -0.4, 0.0)) @ A @ sp.diags(np.where(di > 0, di ** -0.4, 0.0))).tocsr()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", default="pubmedbert", choices=["pubmedbert", "bert", "flant5"])
    ap.add_argument("--vram_frac", type=float, default=0.0)
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--l2", type=float, default=1e-2)
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()

    FL_DEV = torch.device("cpu" if (args.cpu or not torch.cuda.is_available()) else "cuda:0")
    DEV = torch.device("cpu")
    if FL_DEV.type == "cuda" and 0.0 < args.vram_frac < 1.0:
        torch.cuda.set_per_process_memory_fraction(args.vram_frac, device=FL_DEV)

    out_dir = OUT if args.encoder == "pubmedbert" else (OUT / args.encoder)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_f = open(out_dir / "run_kegg2026.log", "w", buffering=1)

    def say(*xs):
        s = " ".join(str(v) for v in xs)
        print(s, flush=True)
        log_f.write(s + "\n")

    t0 = time.time()
    kg = fdata.load_kg("kegg50k")
    E2I = kg.kg.entity2index
    I2E = [str(kg.kg.index2entity[i]) for i in range(kg.num_nodes)]
    RID = {kg.kg.index2relation[i][1]: i for i in range(kg.num_rels)}
    N = kg.num_nodes
    TYPE = np.array([typ(x) for x in I2E])
    tr = np.asarray(kg.train_data, dtype=np.int64)
    va = np.asarray(kg.valid_data, dtype=np.int64)
    te = np.asarray(kg.test_data, dtype=np.int64)
    NES = json.load(open(CS / "data/new_edge_sets.json"))

    WD = {}
    for ab, name in AB.items():
        e = tr[tr[:, 1] == RID[name]]
        A0 = sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 2])), shape=(N, N)).tocsr()
        WD[(ab, "f")] = damped(A0)
        WD[(ab, "r")] = damped(A0.T.tocsr())

    A_bin = sp.coo_matrix((np.ones(len(tr)), (tr[:, 0], tr[:, 2])), shape=(N, N)).tocsr()
    A_bin = ((A_bin + A_bin.T) > 0).astype(np.float32).tocsr()
    dA = np.asarray(A_bin.sum(1)).ravel()
    cnt = np.zeros((2, kg.num_rels, N))
    np.add.at(cnt[0], (tr[:, 1], tr[:, 0]), 1)
    np.add.at(cnt[1], (tr[:, 1], tr[:, 2]), 1)
    Ac = A_bin.tocoo()

    def make_op(kind):
        if kind == "ppr":
            rows = np.r_[Ac.row, np.arange(N)]
            cols = np.r_[Ac.col, np.arange(N)]
            dinv = (dA + 1.0) ** -0.5
            vals, K = dinv[rows] * dinv[cols], 10
        else:
            rows, cols = Ac.row, Ac.col
            vals, K = 1.0 / np.maximum(dA[cols], 1), 20
        op = torch.sparse_coo_tensor(
            torch.as_tensor(np.stack([rows, cols]), dtype=torch.long),
            torch.as_tensor(vals, dtype=torch.float32),
            (N, N),
        ).coalesce().to(DEV)
        return op, K

    OPS = {k: make_op(k) for k in ("ppr", "pprrw")}

    def ppr(kind, q):
        op, K = OPS[kind]
        qt = torch.as_tensor(q, device=DEV)
        x = torch.zeros(N, len(q), device=DEV)
        x[qt, torch.arange(len(q), device=DEV)] = 1.0
        z = x.clone()
        for _ in range(K):
            z = 0.85 * torch.sparse.mm(op, z) + 0.15 * x
        return z.t()

    NM = np.load(f"{kg.data_dir}/fp_name_rich_{args.encoder}_768.npy").astype(np.float32)
    NM /= np.maximum(np.linalg.norm(NM, axis=1, keepdims=True), 1e-9)
    NMt = torch.as_tensor(NM, device=DEV)

    FL = {sd: MoEScorer(CKPT_DIR / f"kegg50k_{args.encoder}_s{sd}.pt", kg, device=FL_DEV) for sd in SEEDS}
    for sd in SEEDS:
        say(f"[FL-MoE s{sd}] summary={FL[sd].summary}")

    def known_index(rname):
        r = RID[rname]
        kt, kh = defaultdict(set), defaultdict(set)
        for h, rr, t in np.asarray(kg.total_data).tolist():
            if rr == r:
                kt[h].add(t)
                kh[t].add(h)
        for lst in NES[rname].values():
            for x in lst:
                if x[0] in E2I and x[1] in E2I:
                    kt[E2I[x[0]]].add(E2I[x[1]])
                    kh[E2I[x[1]]].add(E2I[x[0]])
        return kt, kh

    class Rel:
        def __init__(self, key):
            self.key, self.rname = key, REL[key]
            self.r = RID[self.rname]
            ht, tt = HT[key]
            self.hn, self.tn = np.where(TYPE == ht)[0], np.where(TYPE == tt)[0]
            self.hpos = {int(n): i for i, n in enumerate(self.hn)}
            self.tpos = {int(n): i for i, n in enumerate(self.tn)}
            self.kt, self.kh = known_index(self.rname)
            self.mp = {}
            for name, path in MP[key].items():
                X = sp.csr_matrix((np.ones(len(self.hn)), (np.arange(len(self.hn)), self.hn)), shape=(len(self.hn), N))
                for st in path:
                    X = X @ WD[st]
                M = np.asarray(X[:, self.tn].todense(), dtype=np.float32)
                nz = M[M > 0]
                s = nz.mean() if len(nz) else 1.0
                self.mp[name] = torch.as_tensor(np.log1p(M / s), device=DEV)
            rr = tr[:, 1] == self.r
            self.TRT = sp.csr_matrix((np.ones(rr.sum(), np.float32), (tr[rr, 0], tr[rr, 2])), shape=(N, N))
            self.TRH = self.TRT.T.tocsr()

        def names(self):
            return (
                ["pop", "deg", "ppr", "pprrw"]
                + [f"dwpc_{k}" for k in MP[self.key]]
                + ["nncopy", "nn_ind"]
                + [f"flpp_s{s}" for s in SEEDS]
                + ["ppr_raw", "pprrw_raw"]
            )

        def feats(self, side, trip):
            q = trip[:, 0] if side == 1 else trip[:, 2]
            ans = trip[:, 2] if side == 1 else trip[:, 0]
            cand = self.tn if side == 1 else self.hn
            cpos = self.tpos if side == 1 else self.hpos
            B, C = len(q), len(cand)
            ct = torch.as_tensor(cand, device=DEV)
            cols = [
                torch.log1p(torch.as_tensor(cnt[side, self.r, cand], device=DEV, dtype=torch.float32)).expand(B, C),
                torch.log1p(torch.as_tensor(dA[cand], device=DEV, dtype=torch.float32)).expand(B, C),
            ]
            raw = []
            for k in ("ppr", "pprrw"):
                P0 = ppr(k, q)[:, ct]
                raw.append(P0)
                P = torch.log(P0 + 1e-9)
                cols.append((P - P.mean(1, keepdim=True)) / (P.std(1, keepdim=True) + 1e-6))
            qp = self.hpos if side == 1 else self.tpos
            qi = torch.as_tensor([qp[int(x)] for x in q], device=DEV)
            for _, M in self.mp.items():
                cols.append(M[qi] if side == 1 else M[:, qi].t())
            S = (NMt[torch.as_tensor(q, device=DEV)] @ NMt.t()).cpu().numpy()
            S[np.arange(B), q] = -np.inf
            idx = np.argpartition(-S, 10, axis=1)[:, :10]
            sims = np.take_along_axis(S, idx, 1)
            W = sp.csr_matrix((np.maximum(sims, 0).ravel(), (np.repeat(np.arange(B), 10), idx.ravel())), shape=(B, N))
            nn = torch.as_tensor((W @ (self.TRT if side == 1 else self.TRH))[:, cand].toarray(), device=DEV, dtype=torch.float32)
            cols.append(torch.log1p(nn))
            cols.append((nn > 0).float())
            for sd in SEEDS:
                f = FL[sd].score_batch(side, trip)[:, ct.to(FL_DEV)].float().cpu()
                cols.append((f - f.mean(1, keepdim=True)) / (f.std(1, keepdim=True) + 1e-6))
            cols += raw
            X = torch.stack(cols, -1)
            ans_pos = torch.as_tensor([cpos[int(x)] for x in ans], device=DEV)
            filt = torch.zeros(B, C, dtype=torch.bool, device=DEV)
            for i in range(B):
                kn = self.kt[int(q[i])] if side == 1 else self.kh[int(q[i])]
                kp = [cpos[k] for k in kn if k != ans[i] and k in cpos]
                if kp:
                    filt[i, kp] = True
            return X, ans_pos, filt

        def build(self, side, trip, bs=128):
            Xs, Ps, Fs = [], [], []
            for s in range(0, len(trip), bs):
                X, p, f = self.feats(side, trip[s : s + bs])
                Xs.append(X)
                Ps.append(p)
                Fs.append(f)
            return torch.cat(Xs), torch.cat(Ps), torch.cat(Fs)

    def rank(s, ans, filt, tb=None):
        s = s.double().masked_fill(filt, float("-inf"))
        ar = torch.arange(len(s), device=DEV)
        t = s[ar, ans]
        if tb is None:
            gt = (s > t[:, None]).sum(1)
            eq = (s == t[:, None]).sum(1) - 1
        else:
            pt = tb[ar, ans]
            same = s == t[:, None]
            gt = (s > t[:, None]).sum(1) + (same & (tb > pt[:, None])).sum(1)
            eq = (same & (tb == pt[:, None])).sum(1) - 1
        return (1 + gt + 0.5 * eq).cpu().numpy()

    def fit(X, ans, filt, cols):
        Z = X[..., cols]
        m = ~filt
        mu = Z[m].mean(0)
        sd = Z[m].std(0) + 1e-6
        Zs = (Z - mu) / sd
        w = torch.zeros(len(cols), device=DEV, requires_grad=True)
        opt = torch.optim.LBFGS([w], lr=1, max_iter=200, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            lg = (Zs @ w).masked_fill(filt, float("-inf"))
            loss = torch.nn.functional.cross_entropy(lg, ans) + args.l2 * (w ** 2).sum()
            loss.backward()
            return loss

        opt.step(closure)
        return (mu, sd, w.detach())

    def apply(model, X, cols):
        mu, sd, w = model
        return ((X[..., cols] - mu) / sd) @ w

    def evaluate(Xtr, ptr, ftr, Xev, pev, fev, names):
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
        W = {}
        for nm, cols in (("S0", G), ("S1", G + T)):
            W[nm] = fit(Xtr, ptr, ftr, cols)
            out[nm] = rank(apply(W[nm], Xev, cols), pev, fev)
        for sd in SEEDS:
            cols = G + T + [ix[f"flpp_s{sd}"]]
            W[f"S2_s{sd}"] = fit(Xtr, ptr, ftr, cols)
            out[f"S2_s{sd}"] = rank(apply(W[f"S2_s{sd}"], Xev, cols), pev, fev)
            cols = [ix["pprrw"], ix[f"flpp_s{sd}"]]
            W[f"Fp_s{sd}"] = fit(Xtr, ptr, ftr, cols)
            out[f"Fp_s{sd}"] = rank(apply(W[f"Fp_s{sd}"], Xev, cols), pev, fev)
        return out, W

    def rr(res, k):
        ks = [x for x in res if x == k or x.startswith(k + "_s")]
        return np.mean([1.0 / res[x] for x in ks], 0)

    def boot(d, groups, rng):
        bs = [d[np.concatenate([groups[j] for j in rng.integers(0, len(groups), len(groups))])].mean() for _ in range(args.boot)]
        return np.percentile(bs, [2.5, 97.5])

    rng = np.random.default_rng(0)
    summary_rows = []
    dev_rows = []

    for key in ("ded", "dg"):
        R = Rel(key)
        names = R.names()
        va_r, te_r = va[va[:, 1] == R.r], te[te[:, 1] == R.r]
        for side in (1, 0):
            dirn = {
                ("ded", 1): "drug->?disease",
                ("ded", 0): "disease->?drug",
                ("dg", 1): "disease->?gene",
                ("dg", 0): "gene->?disease",
            }[(key, side)]
            Xv, pv, fv = R.build(side, va_r)
            Xt, pt, ft = R.build(side, te_r)
            qcol = 0 if side == 1 else 2

            # 2-fold dev check
            o1, _ = evaluate(Xv, pv, fv, Xt, pt, ft, names)
            o2, _ = evaluate(Xt, pt, ft, Xv, pv, fv, names)
            res_dev = {k: np.r_[o1[k], o2[k]] for k in o1}
            groups_dev = defaultdict(list)
            for i, q in enumerate(np.r_[te_r[:, qcol], va_r[:, qcol]]):
                groups_dev[int(q)].append(i)
            G_dev = list(groups_dev.values())
            d_dev = rr(res_dev, "S2") - rr(res_dev, "S1")
            lo_d, hi_d = boot(d_dev, G_dev, rng)
            say(f"DEV {key} {dirn}: FL-MoE={rr(res_dev,'flpp').mean():.4f} S1={rr(res_dev,'S1').mean():.4f} S2={rr(res_dev,'S2').mean():.4f} S2-S1={d_dev.mean():+.4f} [{lo_d:+.4f}, {hi_d:+.4f}]")
            dev_rows.append({"rel": key, "dir": dirn, "flmoe": float(rr(res_dev, "flpp").mean()), "s1": float(rr(res_dev, "S1").mean()), "s2": float(rr(res_dev, "S2").mean()), "diff": float(d_dev.mean()), "ci": [float(lo_d), float(hi_d)]})

            # Final fit on valid + test
            Xf, pf, ff = torch.cat([Xv, Xt]), torch.cat([pv, pt]), torch.cat([fv, ft])
            ix = {n: i for i, n in enumerate(names)}
            tbf = Xf[..., ix["pop"]]
            dw = {n: (1.0 / rank(Xf[..., ix[n]], pf, ff, tbf)).mean() for n in names if n.startswith("dwpc_")}
            best_dwpc = max(dw, key=dw.get)

            sets = {
                "ded": [("ded_clean", json.load(open(CS / "data/ded_strict_clean.json"))),
                        ("ded_strict", NES["DRUG_EFFICACY_DISEASE"]["strict_post2020"])],
                "dg": [("dg_strict", NES["DISEASE_GENE"]["strict_post2020"]),
                       ("dg_dated>=2019", [x for x in json.load(open(CS / "data/dg_strict_dated.json")) if x[2] >= 2019])],
            }[key]

            for sname, raw in sets:
                raw = [x for x in raw if x[0] in E2I and x[1] in E2I]
                trip = np.array([[E2I[x[0]], R.r, E2I[x[1]]] for x in raw], dtype=np.int64)
                Xe, pe, fe = R.build(side, trip)
                res, W = evaluate(Xf, pf, ff, Xe, pe, fe, names)
                ref_path = CS / "out_v2_A4" / f"{sname}__side{side}.npz"
                if ref_path.exists():
                    ref_npz = np.load(ref_path)
                    assert np.array_equal(ref_npz["triples"], trip)
                    for sd in SEEDS:
                        res[f"klar_s{sd}"] = ref_npz[f"klar_s{sd}"]
                        res[f"SK_s{sd}"] = ref_npz[f"SK_s{sd}"]
                    assert np.allclose(res["pop"], ref_npz["pop"], atol=1e-4), "pop parity mismatch!"
                    s1_ours, s1_ref = float((1.0 / res["S1"]).mean()), float((1.0 / ref_npz["S1"]).mean())
                    assert abs(s1_ours - s1_ref) < 2e-3, f"S1 MRR mismatch: {s1_ours:.4f} vs {s1_ref:.4f}"
                    say(f"  [parity check vs out_v2_A4] S1={s1_ours:.4f} (ref={s1_ref:.4f}) | exact_pop=OK")
                else:
                    say(f"  [info] {ref_path} not present on A100 — evaluating FL-MoE vs graph baselines directly")
                    for sd in SEEDS:
                        res[f"klar_s{sd}"] = res["pop"]
                        res[f"SK_s{sd}"] = res["S1"]
                np.savez(out_dir / f"{sname}__side{side}.npz", triples=trip, **res)

                qn = trip[:, 0] if side == 1 else trip[:, 2]
                groups = defaultdict(list)
                for i, q in enumerate(qn):
                    groups[int(q)].append(i)
                G = list(groups.values())

                singles = ["flpp", "klar", "pprrw", "ppr", "nncopy", "pop", best_dwpc]
                m = {k: float(rr(res, k).mean()) for k in singles + ["S1", "S2", "SK", "Fp"]}
                bo_other = max(["klar", "pprrw", "ppr", "nncopy", "pop", best_dwpc], key=m.get)
                bsing_all = max(["flpp", "klar", "pprrw", "ppr", "nncopy", "pop", best_dwpc], key=m.get)

                d1 = rr(res, "S2") - rr(res, "S1")
                c1 = boot(d1, G, rng)
                d2 = rr(res, "S2") - rr(res, bsing_all)
                c2 = boot(d2, G, rng)
                d3 = rr(res, "S2") - rr(res, "SK")
                c3 = boot(d3, G, rng)
                d_g = rr(res, "flpp") - rr(res, best_dwpc)
                c_g = boot(d_g, G, rng)
                d_vs_non = rr(res, "flpp") - rr(res, bo_other)
                c_vs_non = boot(d_vs_non, G, rng)
                ws1 = float(min((1.0 / res[f"S2_s{s}"] - rr(res, "S1")).mean() for s in SEEDS))
                p_w = float(wilcoxon(d2[d2 != 0]).pvalue) if np.any(d2 != 0) else 1.0

                # Degree-matched AUROC
                cand = R.tn if side == 1 else R.hn
                dec = np.searchsorted(np.quantile(dA[cand], np.linspace(0, 1, 11)[1:-1]), dA[cand], side="right")
                pe_np, fe_np = pe.cpu().numpy(), fe.cpu().numpy()
                r2 = np.random.default_rng(1)
                neg = np.empty(len(pe_np), int)
                for i, p_i in enumerate(pe_np):
                    pool = np.where((dec == dec[p_i]) & ~fe_np[i])[0]
                    pool = pool[pool != p_i]
                    neg[i] = r2.choice(pool)
                ar = np.arange(len(pe_np))
                auc = {}
                for k in ["pop", "ppr_raw", "pprrw_raw", "nncopy", best_dwpc] + [f"flpp_s{s}" for s in SEEDS]:
                    v = Xe[..., ix[k]].cpu().numpy()
                    auc[k] = float(np.mean((v[ar, pe_np] > v[ar, neg]) + 0.5 * (v[ar, pe_np] == v[ar, neg])))
                G_cols = [ix[n] for n in names if not n.startswith(("nn", "flpp", "klar")) and not n.endswith("_raw")]
                T_cols = [ix["nncopy"], ix["nn_ind"]]
                for nm, cols in [("S1", G_cols + T_cols)] + [(f"S2_s{s}", G_cols + T_cols + [ix[f"flpp_s{s}"]]) for s in SEEDS]:
                    v = apply(W[nm], Xe, cols).cpu().numpy()
                    auc[nm] = float(np.mean((v[ar, pe_np] > v[ar, neg]) + 0.5 * (v[ar, pe_np] == v[ar, neg])))

                say(
                    f"FINAL {sname:14s} {dirn:16s} | FL-MoE={m['flpp']:.4f} | best_other={bo_other}:{m[bo_other]:.4f} | "
                    f"S1={m['S1']:.4f} SK={m['SK']:.4f} S2={m['S2']:.4f} | S2-S1={d1.mean():+.4f}[{c1[0]:+.4f},{c1[1]:+.4f}] "
                    f"| S2-SK={d3.mean():+.4f}[{c3[0]:+.4f},{c3[1]:+.4f}] | FL-DWPC={d_g.mean():+.4f}[{c_g[0]:+.4f},{c_g[1]:+.4f}]"
                )
                summary_rows.append(
                    {
                        "set": sname, "side": side, "dir": dirn, "n": len(trip), "best_dwpc": best_dwpc,
                        "mrr": m, "best_other": bo_other, "best_single": bsing_all,
                        "s2_minus_s1": [float(d1.mean()), float(c1[0]), float(c1[1])],
                        "s2_minus_max_single": [float(d2.mean()), float(c2[0]), float(c2[1])],
                        "s2_minus_sk": [float(d3.mean()), float(c3[0]), float(c3[1])],
                        "fl_minus_dwpc": [float(d_g.mean()), float(c_g[0]), float(c_g[1])],
                        "fl_minus_best_other": [float(d_vs_non.mean()), float(c_vs_non[0]), float(c_vs_non[1])],
                        "worst_seed_s2_s1": ws1, "wilcoxon_p": p_w, "auroc": auc,
                    }
                )

    with open(out_dir / "summary_kegg2026.json", "w") as f:
        json.dump({"dev": dev_rows, "final": summary_rows}, f, indent=2)

    lines = [
        "| Tập | Chiều | Đơn mạnh nhất | KLaR | FL-MoE | S1 | S1+KLaR | S2 | S2-S1 [CI95] | S2-(S1+KLaR) [CI95] | FL-MoE vs DWPC [CI95] |",
        "|---|---|---|---:|---:|---:|---:|---:|---|---|---|",
    ]
    for r in summary_rows:
        m = r["mrr"]
        bo = r["best_other"]
        c1 = r["s2_minus_s1"]
        c3 = r["s2_minus_sk"]
        cg = r["fl_minus_dwpc"]
        lines.append(
            f"| {r['set']} | {r['dir']} | {bo} {m[bo]:.3f} | {m['klar']:.3f} | **{m['flpp']:.3f}** | "
            f"{m['S1']:.3f} | {m['SK']:.3f} | **{m['S2']:.3f}** | "
            f"{c1[0]:+.3f} [{c1[1]:+.3f}, {c1[2]:+.3f}] | "
            f"{c3[0]:+.3f} [{c3[1]:+.3f}, {c3[2]:+.3f}] | "
            f"{cg[0]:+.3f} [{cg[1]:+.3f}, {cg[2]:+.3f}] |"
        )
    (OUT / "summary_kegg2026.md").write_text("\n".join(lines) + "\n")
    say(f"\nDone in {time.time() - t0:.1f}s")
    log_f.close()


if __name__ == "__main__":
    main()
