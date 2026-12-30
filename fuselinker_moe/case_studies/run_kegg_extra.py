"""Extra FL-MoE evaluations matching main.pdf (FL++ v2):
  1) Case Study 1 Synonym-Leakage Audit (a4_synleak on dg_strict & dg_dated>=2019)
  2) Case Study 1 typed={0, 1, 2} comparison (Appendix Table B.3)
  3) Case Study 7 No-Short-Path evaluation (P1 kegg_valid + P2 ded_clean & dg_strict clean)
  4) 100-negative Sampled evaluation (c1..c4) on saved PubMedBERT s42 checkpoints.

Runs strictly on CPU on saved checkpoints so GPU jobs are untouched.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch

ROOT = Path(__file__).resolve().parents[2]
for p in (str(ROOT), str(Path(__file__).resolve().parent)):
    if p not in sys.path:
        sys.path.insert(0, p)

from fuselinker_plus import data as fdata  # noqa: E402
from fuselinker_plus.evaluate import _known_index  # noqa: E402
from fuselinker_v2.evaluate import detailed_slice_report  # noqa: E402
from moe_scorer import MoEScorer  # noqa: E402

CS_KEGG = ROOT / "case-study/kegg50k"
OUT_V2 = CS_KEGG / "out_v2"
OUT_V2_A4 = CS_KEGG / "out_v2_A4"
OUT_MOE_A4 = ROOT / "fuselinker_moe/case_studies/out_kegg2026"
OUT_EXTRA = ROOT / "fuselinker_moe/case_studies/out_kegg_extra"
CKPT_DIR = ROOT / "fuselinker_moe/out/ckpts"
SEEDS = [42, 43, 44]


def node_type(eid: str) -> str:
    if eid.startswith("HSA:"):
        return "gene"
    if eid.startswith("hsa"):
        return "path"
    return {"D": "drug", "H": "dis", "N": "net"}.get(eid[0], "?")


def boot_ci(vals: np.ndarray, grp: np.ndarray, n_boot: int = 2000, seed: int = 0):
    ug, inv = np.unique(grp, return_inverse=True)
    G = [np.where(inv == g)[0] for g in range(len(ug))]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(G), (n_boot, len(G)))
    sums = np.array([vals[g].sum() for g in G])
    lens = np.array([len(g) for g in G])
    means = sums[idx].sum(1) / lens[idx].sum(1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(vals.mean()), float(lo), float(hi)


_SYNLEAK_STOP = {
    "with", "of", "and", "the", "type", "to", "in", "due", "or", "a", "an",
    "associated", "disease", "syndrome",
}
_SYNLEAK_CODE = re.compile(r"^([A-Z]{2,7})(\d+[A-Z]?)$")


class SynleakFlagger:
    """Exact replica of case-study/kegg50k/scripts/a4_synleak.py when synleak_flags.npz is absent."""

    def __init__(self, kg):
        self.i2e = [str(kg.kg.index2entity[i]) for i in range(kg.num_nodes)]
        self.P = json.load(open(f"{kg.data_dir}/fp_names_rich.json"))
        self.dgtrain = defaultdict(set)
        with open(f"{kg.data_dir}/train.txt") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                h, r, t = line.split("\t")
                if r == "DISEASE_GENE":
                    self.dgtrain[h].add(t)
        self.allpfx = defaultdict(set)
        for k, v in self.P.items():
            if k.startswith("HSA:"):
                for x in self._field(v.get("profile", ""), "Synonyms"):
                    m = _SYNLEAK_CODE.match(x.strip())
                    if m:
                        self.allpfx[m.group(1)].add(k)
        self._fam_cache = {}

    @staticmethod
    def _field(prof: str, key: str):
        m = re.search(rf"{key}: (.*?)(?:\. [A-Z][a-zA-Z ]+:|\.$)", prof)
        return [x.strip() for x in m.group(1).split(";" if ";" in m.group(1) else ",")] if m else []

    @staticmethod
    def _acr(name: str):
        w = [x for x in re.split(r"[\s,\-/()]+", name) if x]
        out = set()
        for ks in (False, True):
            ww = [x for x in w if ks or x.lower() not in _SYNLEAK_STOP]
            if len(ww) >= 2:
                out.add("".join(x[0] for x in ww).upper())
        return out

    def _gsyn(self, g: str):
        return [s.strip() for s in self._field(self.P.get(g, {}).get("profile", ""), "Synonyms")]

    def _families(self, H: str):
        if H in self._fam_cache:
            return self._fam_cache[H]
        p = self.P.get(H, {})
        prof = p.get("profile", "")
        names = (
            [p.get("name", "")]
            + self._field(prof, "Synonyms")
            + self._field(prof, "Subtypes")
            + self._field(prof, "Broader disease")
        )
        fam = set().union(*[self._acr(n) for n in names if n]) if any(names) else set()
        c = Counter(
            _SYNLEAK_CODE.match(s).group(1)
            for g in self.dgtrain[H]
            for s in set(self._gsyn(g))
            if _SYNLEAK_CODE.match(s)
        )
        fam |= {k for k, v in c.items() if v >= 2 and v / max(len(self.allpfx[k]), 1) >= 0.3}
        fam = {f for f in fam if len(f) >= 2}
        self._fam_cache[H] = fam
        return fam

    def is_flagged(self, H: str, g: str) -> bool:
        fam = self._families(H)
        for s in self._gsyn(g):
            m = _SYNLEAK_CODE.match(s)
            if m and m.group(1) in fam:
                return True
        sym = self.P.get(g, {}).get("name", "").split(" ")[0]
        if len(sym) >= 3 and re.search(rf"\b{re.escape(sym)}\b", self.P.get(H, {}).get("profile", "")):
            return True
        return False

    def flag_triples(self, triples: np.ndarray) -> np.ndarray:
        return np.array([self.is_flagged(self.i2e[int(h)], self.i2e[int(g)]) for h, _, g in triples], dtype=bool)


class NonLearnedBaselines:
    """Exact replica of non-learned baselines in case-study/kegg50k/scripts/score_new_edges.py."""

    def __init__(self, kg, cnt: np.ndarray, node_types: np.ndarray):
        self.kg = kg
        self.N = kg.num_nodes
        self.cnt = cnt
        self.CNT = torch.as_tensor(cnt, dtype=torch.float64)
        self.node_types = node_types
        tr = np.asarray(kg.train_data, dtype=np.int64)
        A = sp.coo_matrix((np.ones(len(tr)), (tr[:, 0], tr[:, 2])), shape=(self.N, self.N)).tocsr()
        self.A = ((A + A.T) > 0).astype(np.float32).tocsr()
        self.dA = np.asarray(self.A.sum(1)).ravel()
        self.AW = (
            self.A
            @ sp.diags(np.where(self.dA > 1, 1.0 / np.log(np.maximum(self.dA, 2)), 0.0).astype(np.float32))
        ).tocsr()

        NM = np.load(f"{kg.data_dir}/fp_name_rich_pubmedbert_768.npy").astype(np.float32)
        assert NM.shape[0] == self.N
        NM /= np.maximum(np.linalg.norm(NM, axis=1, keepdims=True), 1e-9)
        self.NM = NM
        self.TR_T = [
            sp.csr_matrix(
                (np.ones((tr[:, 1] == r).sum(), np.float32), (tr[tr[:, 1] == r, 0], tr[tr[:, 1] == r, 2])),
                shape=(self.N, self.N),
            )
            for r in range(kg.num_rels)
        ]
        self.TR_H = [m.T.tocsr() for m in self.TR_T]

        Ac = self.A.tocoo()
        self.ppr_ops = {}
        for kind in ("ppr", "pprrw"):
            if kind == "ppr":
                rows = np.r_[Ac.row, np.arange(self.N)]
                cols = np.r_[Ac.col, np.arange(self.N)]
                dinv = (self.dA + 1.0) ** -0.5
                vals, K = dinv[rows] * dinv[cols], 10
            else:
                rows, cols = Ac.row, Ac.col
                vals, K = 1.0 / np.maximum(self.dA[cols], 1), 20
            op = torch.sparse_coo_tensor(
                torch.as_tensor(np.stack([rows, cols]), dtype=torch.long),
                torch.as_tensor(vals, dtype=torch.float32),
                (self.N, self.N),
            ).coalesce()
            self.ppr_ops[kind] = (op, K)

    def _ranks_from_scores(self, triples, known_h, known_t, typed: int, score_fn, tiebreak: bool):
        E = len(triples)
        out = np.empty(2 * E, dtype=np.float64)
        for side in (0, 1):
            for s in range(0, E, 256):
                b = triples[s : s + 256]
                bt = torch.as_tensor(b, dtype=torch.long)
                sc = score_fn(side, bt).double().clone()
                ar = torch.arange(len(b))
                ans = b[:, 0] if side == 0 else b[:, 2]
                at = torch.as_tensor(ans, dtype=torch.long)
                tgt = sc[ar, at].clone()
                for i, (h, r, t) in enumerate(b.tolist()):
                    kn = known_h[(r, t)] if side == 0 else known_t[(h, r)]
                    kn = [k for k in kn if k != ans[i]]
                    if kn:
                        sc[i, kn] = float("-inf")
                    if typed == 1:
                        sc[i, torch.as_tensor(self.node_types != self.node_types[ans[i]])] = float("-inf")
                if typed == 2:
                    sc[self.CNT[side][bt[:, 1]] <= 0] = float("-inf")
                sc[ar, at] = tgt
                if tiebreak:
                    pb = self.CNT[side][bt[:, 1]]
                    pt = pb[ar, at]
                    same = sc == tgt[:, None]
                    gt = (sc > tgt[:, None]).sum(1).double() + (same & (pb > pt[:, None])).sum(1).double()
                    eq = (same & (pb == pt[:, None])).sum(1).double() - 1.0
                else:
                    gt = (sc > tgt[:, None]).sum(1).double()
                    eq = (sc == tgt[:, None]).sum(1).double() - 1.0
                out[side * E + s : side * E + s + len(b)] = (1.0 + gt + 0.5 * eq).cpu().numpy()
        return out

    def compute(self, triples, known_h, known_t, typed: int, models):
        res = {}
        if "pop" in models:
            res["pop"] = self._ranks_from_scores(
                triples, known_h, known_t, typed, lambda side, b: self.CNT[side][b[:, 1]], tiebreak=False
            )

        def _two_hop(M):
            def fn(side, b):
                q = (b[:, 2] if side == 0 else b[:, 0]).numpy()
                S = (M[q] @ self.A).toarray().astype(np.float64)
                S[np.arange(len(q)), q] = 0.0
                return torch.as_tensor(S)
            return fn

        if "pc" in models:
            res["pc"] = self._ranks_from_scores(triples, known_h, known_t, typed, _two_hop(self.A), tiebreak=True)
        if "aa" in models:
            res["aa"] = self._ranks_from_scores(triples, known_h, known_t, typed, _two_hop(self.AW), tiebreak=True)
        if "nncopy" in models:
            def fn_nn(side, b):
                q = (b[:, 2] if side == 0 else b[:, 0]).numpy()
                rb = b[:, 1].numpy()
                S = self.NM[q] @ self.NM.T
                S[np.arange(len(q)), q] = -np.inf
                idx = np.argpartition(-S, 10, axis=1)[:, :10]
                sims = np.take_along_axis(S, idx, 1)
                out = np.zeros((len(q), self.N), dtype=np.float64)
                for r in np.unique(rb):
                    m = np.where(rb == r)[0]
                    W = sp.csr_matrix(
                        (np.maximum(sims[m], 0).ravel(), (np.repeat(np.arange(len(m)), 10), idx[m].ravel())),
                        shape=(len(m), self.N),
                    )
                    out[m] = (W @ (self.TR_H[r] if side == 0 else self.TR_T[r])).toarray()
                return torch.as_tensor(out)
            res["nncopy"] = self._ranks_from_scores(triples, known_h, known_t, typed, fn_nn, tiebreak=True)

        for kind in ("ppr", "pprrw"):
            if kind in models:
                op, K = self.ppr_ops[kind]
                def make_fn(op=op, K=K):
                    def fn(side, b):
                        q = b[:, 2] if side == 0 else b[:, 0]
                        x = torch.zeros(self.N, len(q), dtype=torch.float32)
                        x[q, torch.arange(len(q))] = 1.0
                        z = x.clone()
                        for _ in range(K):
                            z = 0.85 * torch.sparse.mm(op, z) + 0.15 * x
                        S = z.t().double()
                        S[torch.arange(len(q)), q] = 0.0
                        return S
                    return fn
                res[kind] = self._ranks_from_scores(triples, known_h, known_t, typed, make_fn(), tiebreak=True)
        return res


def run_synleak(kg, flagger: SynleakFlagger):
    syn_p = CS_KEGG / "out_A4/synleak_flags.npz"
    syn = np.load(syn_p) if syn_p.exists() else None
    if syn is None:
        print(f"[SYNLEAK INFO] {syn_p} not present — computing synonym-leakage flags on the fly", flush=True)
    out = {}
    for sname in ("dg_strict", "dg_dated>=2019"):
        for side, dname in ((1, "disease->?gene"), (0, "gene->?disease")):
            dm_p = OUT_MOE_A4 / f"{sname}__side{side}.npz"
            dv_p = OUT_V2_A4 / f"{sname}__side{side}.npz"
            if not dm_p.exists():
                print(f"[SYNLEAK SKIP] missing {dm_p}", flush=True)
                continue
            dm = np.load(dm_p)
            t = dm["triples"]
            fl = syn[sname.replace(">=", "_ge")] if syn is not None else flagger.flag_triples(t)
            dv = np.load(dv_p) if dv_p.exists() else None
            if dv is not None:
                assert (t == dv["triples"]).all()
            q = t[:, 0] if side == 1 else t[:, 2]

            def rr(d, k):
                ks = [x for x in d.files if x == k or (x.startswith(k + "_s") and x[len(k) + 2 :].isdigit())]
                return np.mean([1.0 / d[x] for x in ks], 0)

            has_real_klar = dv is not None or (
                "klar_s42" in dm.files and not np.allclose(dm["klar_s42"], dm["pop"])
            )
            other_keys = ("klar", "pprrw", "ppr", "nncopy", "pop") if has_real_klar else ("pprrw", "ppr", "nncopy", "pop")
            M = {
                "moe": rr(dm, "flpp"), "S2_moe": rr(dm, "S2"),
                "pprrw": rr(dm, "pprrw"), "ppr": rr(dm, "ppr"),
                "nncopy": rr(dm, "nncopy"), "pop": rr(dm, "pop"), "S1": rr(dm, "S1"),
            }
            if has_real_klar:
                M["klar"] = rr(dm, "klar")
            if dv is not None:
                M["v2"] = rr(dv, "flpp")
                M["S2_v2"] = rr(dv, "S2")

            for lab, m in (("flagged", fl), ("UNflagged", ~fl)):
                best = max(other_keys, key=lambda k: M[k][m].mean())
                d_s2, lo1, hi1 = boot_ci((M["S2_moe"] - M["S1"])[m], q[m], n_boot=5000)
                d_mb, lo2, hi2 = boot_ci((M["moe"] - M[best])[m], q[m], n_boot=5000)
                key = f"{sname}|{dname}|{lab}"
                out[key] = {
                    "n": int(m.sum()),
                    "fl_moe": float(M["moe"][m].mean()),
                    "fl_v2": float(M["v2"][m].mean()) if "v2" in M else None,
                    "S1": float(M["S1"][m].mean()),
                    "S2_moe": float(M["S2_moe"][m].mean()),
                    "S2_v2": float(M["S2_v2"][m].mean()) if "S2_v2" in M else None,
                    "best_other": best,
                    "best_other_mrr": float(M[best][m].mean()),
                    "s2_minus_s1": [d_s2, lo1, hi1],
                    "moe_minus_best": [d_mb, lo2, hi2],
                }
                v2_str = f"{out[key]['fl_v2']:.4f}" if out[key]["fl_v2"] is not None else "n/a"
                print(
                    f"[SYNLEAK] {key:38s} n={m.sum():3d} FL-MoE={out[key]['fl_moe']:.4f} (v2={v2_str}) "
                    f"S2={out[key]['S2_moe']:.4f} best={best}:{out[key]['best_other_mrr']:.4f} "
                    f"S2-S1={d_s2:+.4f}[{lo1:+.4f},{hi1:+.4f}] MoE-best={d_mb:+.4f}[{lo2:+.4f},{hi2:+.4f}]",
                    flush=True,
                )
    return out


def compute_ranks_for_set(scorers, kg, triples, known_h, known_t, cnt, node_types, typed: int):
    E = len(triples)
    CNT_T = torch.as_tensor(cnt, dtype=torch.float64)
    res = {}
    for sd, sc_obj in scorers.items():
        ranks = np.empty(2 * E, dtype=np.float64)
        for side in (0, 1):
            for s in range(0, E, 256):
                b = triples[s : s + 256]
                sc = sc_obj.score_batch(side, b).clone()
                ar = torch.arange(len(b))
                ans = b[:, 0] if side == 0 else b[:, 2]
                at = torch.as_tensor(ans, dtype=torch.long)
                tgt = sc[ar, at].clone()
                for i, (h, r, t) in enumerate(b.tolist()):
                    kn = known_h[(r, t)] if side == 0 else known_t[(h, r)]
                    kn = [k for k in kn if k != ans[i]]
                    if kn:
                        sc[i, kn] = float("-inf")
                    if typed == 1:
                        sc[i, torch.as_tensor(node_types != node_types[ans[i]])] = float("-inf")
                if typed == 2:
                    sc[CNT_T[side][torch.as_tensor(b[:, 1], dtype=torch.long)] <= 0] = float("-inf")
                sc[ar, at] = tgt
                gt = (sc > tgt[:, None]).sum(1).double()
                eq = (sc == tgt[:, None]).sum(1).double() - 1.0
                ranks[side * E + s : side * E + s + len(b)] = (1.0 + gt + 0.5 * eq).cpu().numpy()
        res[sd] = ranks
    return res


def run_typed_and_cs7(kg, flagger: SynleakFlagger):
    N = kg.num_nodes
    tr = np.asarray(kg.train_data, dtype=np.int64)
    E2I = kg.kg.entity2index
    I2E = [str(kg.kg.index2entity[i]) for i in range(N)]
    RNAME = {kg.kg.index2relation[i][1]: i for i in range(kg.num_rels)}
    TYPE = np.array([node_type(x) for x in I2E])
    NES = json.load(open(CS_KEGG / "data/new_edge_sets.json"))
    cnt = np.zeros((2, kg.num_rels, N), dtype=np.float64)
    np.add.at(cnt[0], (tr[:, 1], tr[:, 0]), 1)
    np.add.at(cnt[1], (tr[:, 1], tr[:, 2]), 1)

    scorers = {sd: MoEScorer(CKPT_DIR / f"kegg50k_pubmedbert_s{sd}.pt", kg, device="cpu") for sd in SEEDS}
    nl_bases = None

    def get_nl_bases():
        nonlocal nl_bases
        if nl_bases is None:
            nl_bases = NonLearnedBaselines(kg, cnt, TYPE)
        return nl_bases

    def get_known(rel_name):
        kh, kt = defaultdict(set), defaultdict(set)
        for h, r, t in np.asarray(kg.total_data).tolist():
            kt[(h, r)].add(t)
            kh[(r, t)].add(h)
        if rel_name is not None:
            rid = RNAME[rel_name]
            for _, lst in NES[rel_name].items():
                for x in lst:
                    if x[0] in E2I and x[1] in E2I:
                        kt[(E2I[x[0]], rid)].add(E2I[x[1]])
                        kh[(rid, E2I[x[1]])].add(E2I[x[0]])
        return kh, kt

    def load_set_triples(set_name):
        if set_name == "kegg_valid":
            return None, np.asarray(kg.valid_data, dtype=np.int64)
        if set_name == "ded_clean":
            rel = "DRUG_EFFICACY_DISEASE"
            raw = json.load(open(CS_KEGG / "data/ded_strict_clean.json"))
        elif set_name == "dg_strict":
            rel = "DISEASE_GENE"
            raw = NES[rel]["strict_post2020"]
        else:
            raise ValueError(set_name)
        rid = RNAME[rel]
        trip = np.array([[E2I[x[0]], rid, E2I[x[1]]] for x in raw if x[0] in E2I and x[1] in E2I], dtype=np.int64)
        return rel, trip

    # 1) typed = 0, 1, 2 (Appendix Table B.3 counterpart)
    typed_res = {}
    ranks_typed2_cache = {}
    base_typed2_cache = {}
    for set_name, side, label in (
        ("ded_clean", 1, "ded_clean drug->?disease"),
        ("dg_strict", 1, "dg_strict disease->?gene"),
    ):
        rel, trip = load_set_triples(set_name)
        E = len(trip)
        kh, kt = get_known(rel)
        q_ent = trip[:, 0] if side == 1 else trip[:, 2]
        sl = slice(side * E, (side + 1) * E)
        for tmode in (0, 1, 2):
            v2_rr = None
            if tmode == 1:
                dm = np.load(OUT_MOE_A4 / f"{set_name}__side{side}.npz")
                assert (dm["triples"] == trip).all()
                fl_rr = np.mean([1.0 / dm[f"flpp_s{s}"] for s in SEEDS], 0)
                base_rr = {k: (1.0 / dm[k]) for k in ("ppr", "pprrw", "nncopy")}
                dv_p = OUT_V2_A4 / f"{set_name}__side{side}.npz"
                if dv_p.exists():
                    dv = np.load(dv_p)
                    v2_rr = np.mean([1.0 / dv[f"flpp_s{s}"] for s in SEEDS], 0)
            else:
                rdict = compute_ranks_for_set(scorers, kg, trip, kh, kt, cnt, TYPE, typed=tmode)
                if tmode == 2:
                    ranks_typed2_cache[set_name] = rdict
                fl_rr = np.mean([1.0 / rdict[s][sl] for s in SEEDS], 0)
                ref_p = OUT_V2 / f"{set_name}__typed{tmode}.npz"
                if ref_p.exists():
                    ref = np.load(ref_p)
                    assert (ref["triples"] == trip).all()
                    base_rr = {k: (1.0 / ref[k][sl]) for k in ("ppr", "pprrw", "nncopy")}
                    v2_rr = np.mean([1.0 / ref[f"flpp_s{s}"][sl] for s in SEEDS], 0)
                else:
                    need = ("pop", "pc", "aa", "nncopy", "ppr", "pprrw") if tmode == 2 else ("ppr", "pprrw", "nncopy")
                    b_ranks = get_nl_bases().compute(trip, kh, kt, typed=tmode, models=need)
                    if tmode == 2:
                        base_typed2_cache[set_name] = b_ranks
                    base_rr = {k: (1.0 / b_ranks[k][sl]) for k in ("ppr", "pprrw", "nncopy")}
            best_b = max(base_rr.keys(), key=lambda k: base_rr[k].mean())
            diff, lo, hi = boot_ci(fl_rr - base_rr[best_b], q_ent, n_boot=5000)
            row = {
                "set": label, "typed": tmode,
                "fl_moe": float(fl_rr.mean()), "fl_v2": float(v2_rr.mean()) if v2_rr is not None else None,
                "ppr": float(base_rr["ppr"].mean()), "pprrw": float(base_rr["pprrw"].mean()), "nncopy": float(base_rr["nncopy"].mean()),
                "best_base": best_b, "moe_minus_best": [diff, lo, hi],
            }
            typed_res[f"{set_name}|typed={tmode}"] = row
            v2_str = f"{row['fl_v2']:.4f}" if row["fl_v2"] is not None else "n/a"
            print(
                f"[TYPED {tmode}] {label:25s} FL-MoE={row['fl_moe']:.4f} (v2={v2_str}) "
                f"PPR={row['ppr']:.4f} PPR-rw={row['pprrw']:.4f} nncopy={row['nncopy']:.4f} "
                f"MoE-best={diff:+.4f}[{lo:+.4f},{hi:+.4f}]",
                flush=True,
            )

    # 2) Case Study 7: No-Short-Path (path > 2)
    rel_v, trip_v = load_set_triples("kegg_valid")
    kh_v, kt_v = get_known(rel_v)
    ranks_typed2_cache["kegg_valid"] = compute_ranks_for_set(scorers, kg, trip_v, kh_v, kt_v, cnt, TYPE, typed=2)
    if not (OUT_V2 / "kegg_valid__typed2.npz").exists():
        base_typed2_cache["kegg_valid"] = get_nl_bases().compute(
            trip_v, kh_v, kt_v, typed=2, models=("pop", "pc", "aa", "nncopy", "ppr", "pprrw")
        )

    A = sp.coo_matrix((np.ones(len(tr)), (tr[:, 0], tr[:, 2])), shape=(N, N)).tocsr()
    A = ((A + A.T) > 0).astype(np.float32).tocsr()
    A2 = (A @ A).tocsr()

    def path_le2(q, a):
        return np.array([(A[x, y] > 0) or (A2[x, y] > 0) for x, y in zip(q, a)])

    NJ = json.load(open(f"{kg.data_dir}/fp_names_rich.json"))

    def core(i):
        c = (NJ.get(I2E[i], {}).get("name", "") or "").split(" (")[0].strip().lower()
        return c if len(c) >= 3 else ""

    def prof(i):
        d = NJ.get(I2E[i], {})
        return ((d.get("profile") or "") + " " + (d.get("name") or "")).lower()

    def lex(c, txt):
        return bool(c) and re.search(r"(?<![a-z0-9])" + re.escape(c) + r"(?![a-z0-9])", txt) is not None

    syn_p = CS_KEGG / "out_A4/synleak_flags.npz"
    if syn_p.exists():
        syn = np.load(syn_p)["dg_strict"]
    else:
        _, dg_trip = load_set_triples("dg_strict")
        syn = flagger.flag_triples(dg_trip)

    def load_cs7_set(sname):
        ref_p = OUT_V2 / f"{sname}__typed2.npz"
        if ref_p.exists():
            d_ref = np.load(ref_p)
            t = d_ref["triples"]
            bases = ["pop", "pc", "aa", "nncopy", "ppr", "pprrw", "klar"]
            rr = {
                k: np.mean([1.0 / d_ref[f"{k}_s{s}"] for s in SEEDS], 0)
                if f"{k}_s42" in d_ref.files
                else 1.0 / d_ref[k]
                for k in bases
            }
            rr["fl_v2"] = np.mean([1.0 / d_ref[f"flpp_s{s}"] for s in SEEDS], 0)
        else:
            _, t = load_set_triples(sname)
            b_ranks = base_typed2_cache[sname]
            bases = ["pop", "pc", "aa", "nncopy", "ppr", "pprrw"]
            rr = {k: 1.0 / b_ranks[k] for k in bases}
        E = len(t)
        q = np.r_[t[:, 2], t[:, 0]]
        a = np.r_[t[:, 0], t[:, 2]]
        side = np.r_[np.zeros(E, int), np.ones(E, int)]
        moe_seeds = np.stack([1.0 / ranks_typed2_cache[sname][s] for s in SEEDS])
        rr["fl_moe"] = moe_seeds.mean(0)
        return dict(q=q, a=a, side=side, rr=rr, moe_seeds=moe_seeds, t=t, bases=bases)

    def summarize_cs7(name, D, mask):
        rr = {k: v[mask] for k, v in D["rr"].items()}
        grp = D["side"][mask] * 10**7 + D["q"][mask]
        bases = D["bases"]
        best = max(bases, key=lambda k: rr[k].mean())
        diff, lo, hi = boot_ci(rr["fl_moe"] - rr[best], grp, n_boot=2000)
        ws = float((D["moe_seeds"][:, mask].mean(1) - rr[best].mean()).min())
        passed = bool(diff > 0 and lo > 0 and ws > 0)
        row = {
            "slice": name,
            "n": int(mask.sum()),
            "n_q": int(len(np.unique(grp))),
            "scores": {k: float(v.mean()) for k, v in rr.items()},
            "best_base": best,
            "moe_minus_best": [diff, lo, hi],
            "worst_seed_margin": ws,
            "pass": passed,
        }
        v2_str = f"{row['scores']['fl_v2']:.4f}" if "fl_v2" in row["scores"] else "n/a"
        print(
            f"[CS7] {name:38s} n={row['n']:4d} FL-MoE={row['scores']['fl_moe']:.4f} (v2={v2_str}) "
            f"best={best}:{row['scores'][best]:.4f} diff={diff:+.4f}[{lo:+.4f},{hi:+.4f}] ws={ws:+.4f} => {'PASS' if passed else 'FAIL'}",
            flush=True,
        )
        return row

    cs7_out = {}
    V = load_cs7_set("kegg_valid")
    V["p2"] = path_le2(V["q"], V["a"])
    V["lex"] = np.array([lex(core(a), prof(q)) or lex(core(q), prof(a)) for q, a in zip(V["q"], V["a"])])
    cs7_out["P1_valid_nopath_clean"] = summarize_cs7("P1 kegg_valid no-path & lex-clean", V, ~V["p2"] & ~V["lex"])
    cs7_out["P1_valid_withpath"] = summarize_cs7("kegg_valid with-path (control)", V, V["p2"])

    parts = []
    for sname, drop in (("ded_clean", None), ("dg_strict", syn)):
        D = load_cs7_set(sname)
        E = len(D["t"])
        keep = np.ones(2 * E, bool) if drop is None else np.r_[~drop, ~drop]
        D["p2"] = path_le2(D["q"], D["a"])
        D["keep"] = keep
        parts.append(D)
    cat = lambda k: np.concatenate([P[k] for P in parts])
    common_keys = [k for k in parts[0]["rr"] if all(k in P["rr"] for P in parts)]
    common_bases = [b for b in parts[0]["bases"] if all(b in P["bases"] for P in parts)]
    Pd = dict(
        q=np.concatenate([P["q"] + 10**6 * i for i, P in enumerate(parts)]),
        side=cat("side"),
        rr={k: np.concatenate([P["rr"][k] for P in parts]) for k in common_keys},
        moe_seeds=np.concatenate([P["moe_seeds"] for P in parts], 1),
        bases=common_bases,
    )
    keep_p = cat("keep")
    p2_p = cat("p2")
    cs7_out["P2_2026_nopath_clean"] = summarize_cs7("P2 KEGG-2026 clean no-path", Pd, keep_p & ~p2_p)
    cs7_out["P2_2026_withpath"] = summarize_cs7("KEGG-2026 clean with-path (control)", Pd, keep_p & p2_p)
    return typed_res, cs7_out


@torch.no_grad()
def run_sampled_on_ckpt(data_name: str, ckpt_path: Path):
    kg = fdata.load_kg(data_name)
    sc_obj = MoEScorer(ckpt_path, kg, device="cpu")
    triples = np.asarray(kg.test_data, dtype=np.int64)
    E = len(triples)
    rng = np.random.default_rng(0)
    uniq_nodes = np.unique(triples[:, [0, 2]])
    use_filter = (E <= 25_000 and len(kg.total_data) <= 500_000)
    tails_map, heads_map = _known_index(kg.total_data) if use_filter else (None, None)
    out = np.empty(2 * E, dtype=np.float64)
    neg_k = 100
    for side in (0, 1):
        for s in range(0, E, 256):
            b = triples[s : s + 256]
            B = len(b)
            ans = torch.as_tensor(b[:, 0] if side == 0 else b[:, 2], dtype=torch.long)
            sc = sc_obj.score_batch(side, b)
            tgt = sc.gather(1, ans.view(-1, 1))
            cands_np = uniq_nodes[rng.integers(0, len(uniq_nodes), size=(B, neg_k))]
            cands_t = torch.as_tensor(cands_np, dtype=torch.long)
            cand_sc = sc.gather(1, cands_t)
            cand_sc = cand_sc.masked_fill(cands_t == ans.unsqueeze(1), float("-inf"))
            if use_filter:
                q_np = b[:, 2] if side == 0 else b[:, 0]
                r_np = b[:, 1]
                tbl = heads_map if side == 0 else tails_map
                for row_i in range(B):
                    kl = tbl.get((int(r_np[row_i]), int(q_np[row_i])) if side == 0 else (int(q_np[row_i]), int(r_np[row_i])))
                    if kl:
                        ks = set(kl)
                        mk = np.fromiter((int(c) in ks for c in cands_np[row_i]), dtype=bool, count=neg_k)
                        if mk.any():
                            cand_sc[row_i, torch.as_tensor(mk)] = float("-inf")
            gt = (cand_sc > tgt).sum(1).double()
            eq = (cand_sc == tgt).sum(1).double()
            out[side * E + s : side * E + s + B] = (1.0 + gt + 0.5 * eq).cpu().numpy()
    rep = detailed_slice_report(out, triples, kg.train_degree)
    sm = {r["slice"]: r for r in rep["rows"]}
    dc2 = rep["directional_c2"]
    print(
        f"[SAMPLED-100] {data_name:16s} c4={sm['c4_overall']['MRR']:.4f} H@10={sm['c4_overall']['H@10']:.4f} | "
        f"c1={sm['c1_train_seen']['MRR']:.4f} c2={sm['c2_one_seen']['MRR']:.4f} "
        f"(c2q={dc2['c2_query_unseen']['MRR']:.4f}, c2a={dc2['c2_answer_unseen']['MRR']:.4f}) c3={sm['c3_both_unseen']['MRR']:.4f}",
        flush=True,
    )
    return {"rows": rep["rows"], "directional_c2": dc2}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vram_frac", type=float, default=0.0)
    ap.parse_args()

    t0 = time.time()
    OUT_EXTRA.mkdir(parents=True, exist_ok=True)
    kg = fdata.load_kg("kegg50k")
    flagger = SynleakFlagger(kg)
    syn_out = run_synleak(kg, flagger)
    typed_out, cs7_out = run_typed_and_cs7(kg, flagger)
    sampled_out = {
        "kegg50k": run_sampled_on_ckpt("kegg50k", CKPT_DIR / "kegg50k_pubmedbert_s42.pt"),
        "hetionet_aligned": run_sampled_on_ckpt("hetionet_aligned", CKPT_DIR / "hetionet_pubmedbert_s42.pt"),
    }
    res = {"synleak": syn_out, "typed": typed_out, "cs7": cs7_out, "sampled": sampled_out}
    json.dump(res, open(OUT_EXTRA / "summary_extra.json", "w"), indent=2)
    print(f"\nSaved {OUT_EXTRA / 'summary_extra.json'} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
