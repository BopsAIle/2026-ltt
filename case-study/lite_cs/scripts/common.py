"""Shared harness for the PrismLink-Lite practical case studies (CS9 / CS10).

Gives, for ANY subset of triples from ANY split (valid or test) of ANY dataset:
  * PrismLink-Lite ranks, both untyped (paper protocol) and slot-constrained (typed=2),
  * the cheap baselines of `case-study/caseB/scripts/mine.py`
    (pop, pc, aa, textcos, nncopy, ppr, pprrw), all slot-constrained,
  * per-query metadata used for slicing: answer degree, query degree, 2-hop reachability.

Filtering is always against kg.total_data (train+valid+test), half-ties, 1-indexed ranks,
query order = [head-prediction for every triple] ++ [tail-prediction for every triple],
i.e. bit-for-bit the convention of prismlink_lite/evaluate.py.
"""
from __future__ import annotations

import os
import sys
from argparse import Namespace
from collections import defaultdict

import numpy as np
import scipy.sparse as sp
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
os.environ.setdefault("DGLBACKEND", "pytorch")

HERE = os.path.dirname(os.path.abspath(__file__))
RANKS = os.path.join(HERE, "..", "ranks")
OUT = os.path.join(HERE, "..", "out")
os.makedirs(RANKS, exist_ok=True)
os.makedirs(OUT, exist_ok=True)

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
KNN = 10
BASELINES = ("pop", "pc", "aa", "textcos", "nncopy", "ppr", "pprrw")


# --------------------------------------------------------------------------- dataset
class KGView:
    def __init__(self, ds: str):
        from fuselinker_plus import data as fdata

        self.ds = ds
        self.kg = fdata.load_kg(ds)
        self.N = self.kg.num_nodes
        self.R = self.kg.num_rels
        self.train = np.asarray(self.kg.train_data, dtype=np.int64)
        self.valid = np.asarray(self.kg.valid_data, dtype=np.int64)
        self.test = np.asarray(self.kg.test_data, dtype=np.int64)
        self.deg = np.asarray(self.kg.train_degree, dtype=np.int64)
        self.rel = [self.kg.kg.index2relation[i][1] for i in range(self.R)]
        self.rel2id = {r: i for i, r in enumerate(self.rel)}
        self.data_dir = self.kg.data_dir

        # filter index: known heads/tails over train+valid+test
        tails, heads = defaultdict(list), defaultdict(list)
        for h, r, t in np.asarray(self.kg.total_data, dtype=np.int64).tolist():
            tails[(h, r)].append(t)
            heads[(r, t)].append(h)
        self.known_t = {k: np.unique(v) for k, v in tails.items()}
        self.known_h = {k: np.unique(v) for k, v in heads.items()}

        # slot fill counts from TRAIN only: cnt[side, r, node]; side 0 = head slot
        cnt = np.zeros((2, self.R, self.N), dtype=np.float64)
        np.add.at(cnt[0], (self.train[:, 1], self.train[:, 0]), 1)
        np.add.at(cnt[1], (self.train[:, 1], self.train[:, 2]), 1)
        self.cnt = cnt

        # undirected binary adjacency of the train graph
        und = np.r_[self.train[:, [0, 2]], self.train[:, [2, 0]]]
        A = sp.csr_matrix((np.ones(len(und), np.float32), (und[:, 0], und[:, 1])),
                          shape=(self.N, self.N))
        A.data[:] = 1.0
        self.A = A
        self.dA = np.asarray(A.sum(1)).ravel()
        Waa = sp.diags(np.where(self.dA > 1, 1.0 / np.log(np.maximum(self.dA, 2)), 0.0).astype(np.float32))
        self.AW = (A @ Waa).tocsr()
        self._NM = None
        self._TR = None

    def split(self, name: str) -> np.ndarray:
        return {"train": self.train, "valid": self.valid, "test": self.test}[name]

    def subset(self, split: str, rels) -> np.ndarray:
        """Triples of `split` whose relation is in `rels` (names or ids)."""
        tri = self.split(split)
        ids = {r if isinstance(r, int) else self.rel2id[r] for r in rels}
        return tri[np.isin(tri[:, 1], list(ids))]

    @property
    def NM(self) -> np.ndarray:
        """L2-normalised name embeddings (PubMedBERT, 768d), for textcos / nncopy."""
        if self._NM is None:
            nm = np.load(f"{self.data_dir}/fp_name_rich_pubmedbert_768.npy").astype(np.float32)
            assert nm.shape[0] == self.N
            nm /= np.maximum(np.linalg.norm(nm, axis=1, keepdims=True), 1e-9)
            self._NM = nm
        return self._NM

    def rel_mats(self, r: int):
        """(head->tail, tail->head) train adjacency restricted to relation r."""
        if self._TR is None:
            self._TR = {}
        if r not in self._TR:
            m = self.train[:, 1] == r
            T = sp.csr_matrix((np.ones(int(m.sum()), np.float32),
                               (self.train[m, 0], self.train[m, 2])), shape=(self.N, self.N))
            self._TR[r] = (T, T.T.tocsr())
        return self._TR[r]

    def filtered(self, side: int, h: int, r: int, t: int):
        """Known other answers to mask out for this query."""
        ans = h if side == 0 else t
        kn = self.known_h.get((r, t), ()) if side == 0 else self.known_t.get((h, r), ())
        return [k for k in kn if k != ans]


# --------------------------------------------------------------------------- Lite model
def load_lite(kv: KGView, ckpt_path: str):
    from fuselinker_plus import data as fdata
    from prismlink_lite.model import CompactRelationGraphV2, FuseLinkerV2
    from prismlink_lite.structural import StructuralPairwiseEngine

    c = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    a = Namespace(**c["args"])
    summ = c["summary"]
    gt, _ = fdata.load_graphtext_embedding(kv.data_dir, kv.N, encoder=a.encoder,
                                           version="full", embedding_tag=a.embedding_tag)
    ne, _ = fdata.load_name_embedding(kv.data_dir, kv.N, encoder=a.encoder,
                                      embedding_tag=a.embedding_tag)
    cg = CompactRelationGraphV2(kv.N, kv.R, kv.train, device=DEV, rel_balance_alpha=0.5)
    se = StructuralPairwiseEngine(kv.N, kv.R, kv.train, ne, device=DEV,
                                  knn_k=a.knn_k, ppr_alpha=a.ppr_alpha)
    m = FuseLinkerV2(
        num_nodes=kv.N, num_rels=kv.R, graphtext_embeddings=gt, name_embeddings=ne,
        train_degree=kv.deg, compact_graph=cg, struct_engine=se, dim=a.dim,
        inter_dim=a.inter_dim, rgcn_layers=a.rgcn_layers, num_bases=a.num_bases,
        dropout=a.dropout, ppr_alpha=a.ppr_alpha, ppr_k=a.ppr_k, input_norm=a.input_norm,
        freeze_llm=bool(a.freeze_llm), use_struct_pairwise=bool(a.use_struct_pairwise),
        use_e_id=bool(a.use_e_id), use_rotate=bool(a.use_rotate),
        use_cplx_id=bool(a.use_cplx_id), use_appnp=bool(getattr(a, "use_appnp", 1)),
        use_knn_hom=bool(getattr(a, "use_knn_hom", 1)), use_slot=bool(getattr(a, "use_slot", 1)),
        simple_proj=bool(getattr(a, "simple_proj", 0)),
        channels=[int(c) for c in a.channels.split(",")] if getattr(a, "channels", "") else None,
    ).to(DEV)
    m.load_state_dict(c["state_dict"])
    m.set_pairwise_active(summ["pairwise_used"], blend=summ["pairwise_blend"])
    m.set_graphtext_embeddings(gt)
    m.eval()
    return m, a, summ


# --------------------------------------------------------------------------- ranking core
def _rank_from_scores(s: torch.Tensor, ans: torch.Tensor, pop: torch.Tensor | None,
                      cand: torch.Tensor | None, filt: list, tiebreak: bool) -> np.ndarray:
    """s: [B, N] float64 scores. Returns 1-indexed half-tie ranks [B]."""
    n = s.shape[0]
    ar = torch.arange(n, device=s.device)
    tgt = s[ar, ans].clone()
    pt = pop[ar, ans] if pop is not None else None
    if cand is not None:
        s = s.masked_fill(~cand, float("-inf"))
    for i, kn in enumerate(filt):
        if kn:
            s[i, torch.as_tensor(kn, device=s.device, dtype=torch.long)] = float("-inf")
    s[ar, ans] = tgt
    if tiebreak:
        same = s == tgt[:, None]
        gt = (s > tgt[:, None]).sum(1) + (same & (pop > pt[:, None])).sum(1)
        eq = (same & (pop == pt[:, None])).sum(1) - 1
    else:
        gt = (s > tgt[:, None]).sum(1)
        eq = (s == tgt[:, None]).sum(1) - 1
    return (1.0 + gt.double() + 0.5 * eq.double()).cpu().numpy()


def rank_generic(kv: KGView, triples: np.ndarray, score_fn, slot: bool, tiebreak: bool,
                 batch: int = 256) -> np.ndarray:
    """score_fn(qb, rb, side) -> torch [B, N] scores. Returns ranks [2E]."""
    E = len(triples)
    out = np.empty(2 * E, dtype=np.float64)
    tt = torch.as_tensor(triples, dtype=torch.long, device=DEV)
    cntt = torch.as_tensor(kv.cnt, device=DEV)
    for side in (0, 1):
        for st in range(0, E, batch):
            b = tt[st:st + batch]
            nb = len(b)
            qb = b[:, 2] if side == 0 else b[:, 0]
            ab = b[:, 0] if side == 0 else b[:, 2]
            rb = b[:, 1]
            s = score_fn(qb, rb, side).double()
            pop = cntt[side][rb]
            cand = (pop > 0) if slot else None
            if cand is not None:
                cand = cand.clone()
                cand[torch.arange(nb, device=DEV), ab] = True
            filt = [kv.filtered(side, int(h), int(r), int(t)) for h, r, t in b.tolist()]
            out[side * E + st: side * E + st + nb] = _rank_from_scores(
                s, ab, pop if tiebreak else None, cand, filt, tiebreak)
    return out


# --------------------------------------------------------------------------- baseline score fns
def make_baseline(kv: KGView, kind: str):
    N = kv.N
    if kind == "pop":
        cntt = torch.as_tensor(kv.cnt, device=DEV)
        return lambda qb, rb, side: cntt[side][rb].clone()

    if kind in ("pc", "aa"):
        M = kv.AW if kind == "aa" else kv.A

        def fn(qb, rb, side):
            q = qb.cpu().numpy()
            s = np.asarray((M[q] @ kv.A).todense(), dtype=np.float64)
            s[np.arange(len(q)), q] = 0.0
            return torch.as_tensor(s, device=DEV)
        return fn

    if kind == "textcos":
        NMt = torch.as_tensor(kv.NM, device=DEV)
        return lambda qb, rb, side: (NMt[qb] @ NMt.t()).double()

    if kind == "nncopy":
        NMt = torch.as_tensor(kv.NM, device=DEV)

        def fn(qb, rb, side):
            S = (NMt[qb] @ NMt.t()).double()
            S[torch.arange(len(qb), device=DEV), qb] = -float("inf")
            sims, idx = torch.topk(S, KNN, dim=1)
            sims = sims.clamp(min=0).cpu().numpy()
            idx = idx.cpu().numpy()
            rbn = rb.cpu().numpy()
            out = np.zeros((len(qb), N), dtype=np.float64)
            for r in np.unique(rbn):
                m = np.where(rbn == r)[0]
                W = sp.csr_matrix((sims[m].ravel(),
                                   (np.repeat(np.arange(len(m)), KNN), idx[m].ravel())),
                                  shape=(len(m), N))
                T, Tt = kv.rel_mats(int(r))
                out[m] = np.asarray((W @ (Tt if side == 0 else T)).todense())
            return torch.as_tensor(out, device=DEV)
        return fn

    if kind in ("ppr", "pprrw"):
        Ac = kv.A.tocoo()
        if kind == "ppr":  # symmetric-normalised A+I, alpha .15, K 10 (Lite's own APPNP operator)
            rows = np.r_[Ac.row, np.arange(N)]
            cols = np.r_[Ac.col, np.arange(N)]
            dinv = (kv.dA + 1.0) ** -0.5
            vals, K = dinv[rows] * dinv[cols], 10
        else:              # random-walk PPR, P = D^-1 A, alpha .15, K 20
            rows, cols = Ac.row, Ac.col
            vals, K = 1.0 / np.maximum(kv.dA[cols], 1), 20
        Op = torch.sparse_coo_tensor(
            torch.as_tensor(np.stack([rows, cols]), dtype=torch.long),
            torch.as_tensor(vals, dtype=torch.float32), (N, N)).coalesce().to(DEV)

        def fn(qb, rb, side):
            x = torch.zeros(N, len(qb), device=DEV)
            x[qb, torch.arange(len(qb), device=DEV)] = 1.0
            z = x.clone()
            for _ in range(K):
                z = 0.85 * torch.sparse.mm(Op, z) + 0.15 * x
            S = z.t().double()
            S[torch.arange(len(qb), device=DEV), qb] = 0.0
            return S
        return fn

    raise ValueError(kind)


def make_lite(model):
    ctx = model.prepare()

    @torch.no_grad()
    def fn(qb, rb, side):
        qr = rb + model.R if side == 0 else rb
        return model.score_all(qb, qr, ctx)
    return fn


# --------------------------------------------------------------------------- metadata
def meta(kv: KGView, triples: np.ndarray) -> dict:
    """Per-query metadata, aligned with the [2E] rank vector."""
    E = len(triples)
    q = np.concatenate([triples[:, 2], triples[:, 0]])          # query node
    a = np.concatenate([triples[:, 0], triples[:, 2]])          # answer node
    r = np.concatenate([triples[:, 1], triples[:, 1]])
    side = np.concatenate([np.zeros(E, np.int64), np.ones(E, np.int64)])

    # 2-hop reachability of the answer from the query in the TRAIN graph (direct edge or 1 intermediate)
    A = kv.A
    direct = np.zeros(2 * E, bool)
    hop2 = np.zeros(2 * E, bool)
    A_idx, A_ptr = A.indices, A.indptr
    for i in range(2 * E):
        qi, ai = q[i], a[i]
        nq = A_idx[A_ptr[qi]:A_ptr[qi + 1]]
        if ai in nq:
            direct[i] = True
            hop2[i] = True
            continue
        na = A_idx[A_ptr[ai]:A_ptr[ai + 1]]
        if len(nq) and len(na) and len(np.intersect1d(nq, na, assume_unique=False)):
            hop2[i] = True
    return {"q": q, "a": a, "r": r, "side": side,
            "q_deg": kv.deg[q], "a_deg": kv.deg[a],
            "direct": direct, "hop2": hop2}


# --------------------------------------------------------------------------- metrics
def mrr(ranks) -> float:
    r = np.asarray(ranks, dtype=np.float64)
    return float((1.0 / r).mean()) if len(r) else float("nan")


def hits(ranks, k) -> float:
    r = np.asarray(ranks, dtype=np.float64)
    return float((r <= k).mean()) if len(r) else float("nan")


def boot_ci(diff, n=2000, seed=0):
    """Bootstrap 95% CI of the mean of `diff` (paired per-query RR difference)."""
    d = np.asarray(diff, dtype=np.float64)
    if len(d) == 0:
        return (float("nan"), float("nan"))
    rng = np.random.RandomState(seed)
    m = d[rng.randint(0, len(d), (n, len(d)))].mean(1)
    return (float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5)))
