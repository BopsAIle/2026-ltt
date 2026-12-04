"""Degree-Weighted Path Count (DWPC, damping 0.4) metapath features, Gene -> Compound, on the TRAIN graph.

This is the Rephetio feature family (Himmelstein et al. 2017) and covers the two baselines the
pre-registration marks as "must write": the 3-hop co-perturbation metapath (G-C-G-C) and a degree-aware
path-count family. Every matrix is built from train triples only, so valid/test edges never enter a feature.

Metapath spec: list of (relation_name, 'f'|'r'); 'f' follows head->tail as stored, 'r' follows tail->head.
Hetionet subset: CbG/CdG/CuG have head=Compound tail=Gene; CtD/CpD head=Compound tail=Disease;
DaG/DuG/DdG head=Disease tail=Gene; GiG/GcG/Gr>G head=Gene tail=Gene; CrC Compound-Compound; DrD Disease-Disease.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

DAMP = 0.4


def _damped(A: sp.csr_matrix) -> sp.csr_matrix:
    """W = D_out^-0.4 A D_in^-0.4 (Rephetio DWPC weighting)."""
    A = A.tocsr().astype(np.float64)
    dout = np.asarray(A.sum(1)).ravel()
    din = np.asarray(A.sum(0)).ravel()
    so = np.where(dout > 0, dout ** -DAMP, 0.0)
    si = np.where(din > 0, din ** -DAMP, 0.0)
    return (sp.diags(so) @ A @ sp.diags(si)).tocsr()


class DWPC:
    def __init__(self, kg, symmetric=("GiG", "GcG", "CrC", "DrD")):
        N = kg.N
        tr = kg.train
        self.N = N
        self.W = {}
        for rel in kg.rel_names:
            r = kg.rid(rel)
            e = tr[tr[:, 1] == r]
            A = sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 2])), shape=(N, N)).tocsr()
            if rel in symmetric:
                A = ((A + A.T) > 0).astype(np.float64).tocsr()
            self.W[(rel, "f")] = _damped(A)
            self.W[(rel, "r")] = _damped(A.T.tocsr())

    def paths(self, gene_rows: np.ndarray, metapath, cols: np.ndarray) -> np.ndarray:
        """DWPC from each gene in `gene_rows` to each node in `cols` along `metapath`."""
        B = len(gene_rows)
        X = sp.csr_matrix((np.ones(B), (np.arange(B), gene_rows)), shape=(B, self.N))
        for step in metapath:
            X = X @ self.W[step]
        return np.asarray(X[:, cols].todense())


def metapaths(query_rel: str):
    """Named Gene->Compound metapaths for a CdG or CuG query. Rq = query relation, Ro = the other one."""
    Rq = query_rel
    Ro = "CuG" if query_rel == "CdG" else "CdG"
    return {
        # --- length 1: a different relation between the same two nodes
        "mp_bind": [("CbG", "r")],
        "mp_opp": [(Ro, "r")],
        # --- length 2: via a neighbouring gene (same query relation)
        "mp_GiG": [("GiG", "f"), (Rq, "r")],
        "mp_GcG": [("GcG", "f"), (Rq, "r")],
        "mp_GrG_down": [("Gr>G", "f"), (Rq, "r")],
        "mp_GrG_up": [("Gr>G", "r"), (Rq, "r")],
        # --- length 2: via a disease
        "mp_DaG_CtD": [("DaG", "r"), ("CtD", "r")],
        "mp_DuG_CtD": [("DuG", "r"), ("CtD", "r")],
        "mp_DdG_CtD": [("DdG", "r"), ("CtD", "r")],
        # --- length 2: via a chemically similar compound
        "mp_bind_CrC": [("CbG", "r"), ("CrC", "f")],
        "mp_q_CrC": [(Rq, "r"), ("CrC", "f")],
        # --- length 3: co-perturbation (gene - compound - gene - compound)
        "mp_coperturb": [(Rq, "r"), (Rq, "f"), (Rq, "r")],
        "mp_coperturb_opp": [(Ro, "r"), (Ro, "f"), (Rq, "r")],
    }
