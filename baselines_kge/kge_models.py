"""Classic KGE / GNN baselines (E1) scored against all entities.

Every model exposes ``score_all(h, r) -> [B, N]``: scores of (h, r, ?) for every tail.
Relations are reciprocal: ids in [0, 2R); id r+R is the inverse of r, so the head query
(?, r, t) is answered as (t, r+R, ?). Models follow the original papers; deviations are
noted in the docstrings (all are needed to score against all N entities on one GPU).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def _xavier(n, d):
    w = torch.empty(n, d)
    nn.init.xavier_uniform_(w)
    return nn.Parameter(w)


class KGEBase(nn.Module):
    uses_n3 = False          # multiplicative models: N3 regularisation (Lacroix et al., 2018)

    def __init__(self, num_nodes, num_rels2, dim):
        super().__init__()
        self.N, self.R2, self.d = num_nodes, num_rels2, dim

    def prepare(self):       # called once per step / eval pass (R-GCN computes its encoder here)
        return None

    def reg(self, h, r, t):
        return torch.zeros((), device=h.device)


# --------------------------------------------------------------------- translational
class TransE(KGEBase):
    """Bordes et al. 2013. score = -||h + r - t||_2 (L2 variant)."""

    def __init__(self, N, R2, dim, **kw):
        super().__init__(N, R2, dim)
        self.E, self.Rel = _xavier(N, dim), _xavier(R2, dim)

    def score_all(self, h, r, ctx=None):
        q = self.E[h] + self.Rel[r]
        return -torch.cdist(q, self.E)


class TransR(KGEBase):
    """Lin et al. 2015. score = -||M_r h + r - M_r t||_2, entity dim = relation dim = d."""

    def __init__(self, N, R2, dim, **kw):
        super().__init__(N, R2, dim)
        self.E, self.Rel = _xavier(N, dim), _xavier(R2, dim)
        self.M = nn.Parameter(torch.eye(dim).repeat(R2, 1, 1))     # init = identity (as TransE)

    def score_all(self, h, r, ctx=None):
        out = torch.empty(len(h), self.N, device=h.device)
        for rr in torch.unique(r).tolist():
            m = r == rr

            def f(E, Mr, rel, hh=h[m]):
                return -torch.cdist(E[hh] @ Mr + rel, E @ Mr)

            # checkpoint per relation: only one projected entity table [N, d] alive at a time
            out[m] = checkpoint(f, self.E, self.M[rr], self.Rel[rr], use_reentrant=False) if (self.training and self.N > 100_000) else f(self.E, self.M[rr], self.Rel[rr])
        return out


class RotatE(KGEBase):
    """Sun et al. 2019. h∘r in C^{d/2}, |r_i| = 1. Distance: L2 over the 2·(d/2) real coordinates
    (the original sums complex moduli, which cannot be computed against all N without B×N×d memory)."""

    def __init__(self, N, R2, dim, **kw):
        super().__init__(N, R2, dim)
        self.k = dim // 2
        self.E = _xavier(N, dim)
        self.phase = nn.Parameter(torch.empty(R2, self.k).uniform_(-math.pi, math.pi))

    def score_all(self, h, r, ctx=None):
        e = self.E[h]
        re, im = e[:, : self.k], e[:, self.k :]
        c, s = torch.cos(self.phase[r]), torch.sin(self.phase[r])
        q = torch.cat([re * c - im * s, re * s + im * c], 1)
        return -torch.cdist(q, self.E)


# --------------------------------------------------------------------- bilinear
class DistMult(KGEBase):
    """Yang et al. 2015."""
    uses_n3 = True

    def __init__(self, N, R2, dim, **kw):
        super().__init__(N, R2, dim)
        self.E, self.Rel = _xavier(N, dim), _xavier(R2, dim)

    def score_all(self, h, r, ctx=None):
        return (self.E[h] * self.Rel[r]) @ self.E.t()

    def reg(self, h, r, t):
        return (self.E[h].abs() ** 3).sum(1).mean() + (self.Rel[r].abs() ** 3).sum(1).mean() + (self.E[t].abs() ** 3).sum(1).mean()


class ComplEx(KGEBase):
    """Trouillon et al. 2016. d real numbers = d/2 complex coordinates."""
    uses_n3 = True

    def __init__(self, N, R2, dim, **kw):
        super().__init__(N, R2, dim)
        self.k = dim // 2
        self.E, self.Rel = _xavier(N, dim), _xavier(R2, dim)

    def score_all(self, h, r, ctx=None):
        k = self.k
        hr, hi = self.E[h][:, :k], self.E[h][:, k:]
        rr, ri = self.Rel[r][:, :k], self.Rel[r][:, k:]
        q = torch.cat([hr * rr - hi * ri, hr * ri + hi * rr], 1)   # Re(<h, r, conj(t)>)
        return q @ self.E.t()

    def reg(self, h, r, t):
        k = self.k

        def mod3(x):
            return (torch.sqrt(x[:, :k] ** 2 + x[:, k:] ** 2 + 1e-12) ** 3).sum(1).mean()

        return mod3(self.E[h]) + mod3(self.Rel[r]) + mod3(self.E[t])


class Analogy(KGEBase):
    """Liu et al. 2017, in its equivalent form: half of the coordinates real-diagonal
    (DistMult), half complex-diagonal (ComplEx)."""
    uses_n3 = True

    def __init__(self, N, R2, dim, **kw):
        super().__init__(N, R2, dim)
        self.a = dim // 2
        self.k = (dim - self.a) // 2
        self.E, self.Rel = _xavier(N, dim), _xavier(R2, dim)

    def score_all(self, h, r, ctx=None):
        a, k = self.a, self.k
        eh, er = self.E[h], self.Rel[r]
        q_real = eh[:, :a] * er[:, :a]
        hr, hi = eh[:, a : a + k], eh[:, a + k :]
        rr, ri = er[:, a : a + k], er[:, a + k :]
        q = torch.cat([q_real, hr * rr - hi * ri, hr * ri + hi * rr], 1)
        return q @ self.E.t()

    def reg(self, h, r, t):
        return (self.E[h].abs() ** 3).sum(1).mean() + (self.Rel[r].abs() ** 3).sum(1).mean() + (self.E[t].abs() ** 3).sum(1).mean()


class RESCAL(KGEBase):
    """Nickel et al. 2011. score = h^T M_r t with a full d×d matrix per relation."""
    uses_n3 = True       # regulariser below is L2 (Frobenius), selected by the same flag

    def __init__(self, N, R2, dim, **kw):
        super().__init__(N, R2, dim)
        self.E = _xavier(N, dim)
        self.M = nn.Parameter(torch.randn(R2, dim, dim) / dim)

    def score_all(self, h, r, ctx=None):
        q = torch.bmm(self.E[h].unsqueeze(1), self.M[r]).squeeze(1)
        return q @ self.E.t()

    def reg(self, h, r, t):
        return (self.E[h] ** 2).sum(1).mean() + (self.M[r] ** 2).sum((1, 2)).mean() + (self.E[t] ** 2).sum(1).mean()


# --------------------------------------------------------------------- neural
class ProjE(KGEBase):
    """Shi & Weninger 2017 (ProjE listwise). h_e = tanh(D_e e + D_r r + b_c);
    score = h_e · t + b_p for every candidate t."""

    def __init__(self, N, R2, dim, dropout=0.5, **kw):
        super().__init__(N, R2, dim)
        self.E, self.Rel = _xavier(N, dim), _xavier(R2, dim)
        self.De = nn.Parameter(torch.ones(dim))
        self.Dr = nn.Parameter(torch.ones(dim))
        self.bc = nn.Parameter(torch.zeros(dim))
        self.bp = nn.Parameter(torch.zeros(N))
        self.drop = nn.Dropout(dropout)

    def score_all(self, h, r, ctx=None):
        he = torch.tanh(self.De * self.E[h] + self.Dr * self.Rel[r] + self.bc)
        return self.drop(he) @ self.E.t() + self.bp


class ConvE(KGEBase):
    """Dettmers et al. 2018: 2D reshape (10x20 for dim=200; generalized factor pair for other dims),
    32 3x3 filters, dropout 0.2 / 0.3 / 0.2, batch norm, bias per entity."""

    def __init__(self, N, R2, dim=200, **kw):
        super().__init__(N, R2, dim)
        h = max(d for d in range(1, math.isqrt(dim) + 1) if dim % d == 0)
        w = dim // h
        assert h >= 2 and w >= 3, f"ConvE cannot reshape dim={dim} into 2D grid ({h}x{w})"
        self.h, self.w = h, w
        conv_h, conv_w = 2 * h - 2, w - 2
        self.E, self.Rel = _xavier(N, dim), _xavier(R2, dim)
        self.inp_drop, self.hid_drop, self.feat_drop = nn.Dropout(0.2), nn.Dropout(0.3), nn.Dropout2d(0.2)
        self.conv = nn.Conv2d(1, 32, 3)
        self.bn0, self.bn1, self.bn2 = nn.BatchNorm2d(1), nn.BatchNorm2d(32), nn.BatchNorm1d(dim)
        self.fc = nn.Linear(32 * conv_h * conv_w, dim)
        self.b = nn.Parameter(torch.zeros(N))

    def score_all(self, h, r, ctx=None):
        x = torch.cat(
            [self.E[h].view(-1, 1, self.h, self.w), self.Rel[r].view(-1, 1, self.h, self.w)],
            2,
        )
        x = self.inp_drop(self.bn0(x))
        x = self.feat_drop(F.relu(self.bn1(self.conv(x))))
        x = self.hid_drop(self.fc(x.flatten(1)))
        x = F.relu(self.bn2(x))
        return x @ self.E.t() + self.b


class RGCN(KGEBase):
    """Schlichtkrull et al. 2018: 2-layer R-GCN encoder (basis decomposition, self-loop,
    1/c_{i,r} normalisation, learned input embeddings, no text) + DistMult decoder.
    Messages are aggregated per relation before the linear map (same result, less memory).
    The message graph is the train graph with both directions; edges are dropped at train time."""

    def __init__(self, N, R2, dim, train_triples=None, num_bases=8, layers=2, dropout=0.2, edge_drop=0.2, **kw):
        super().__init__(N, R2, dim)
        self.E = _xavier(N, dim)
        self.Rel = _xavier(R2, dim)
        self.layers = layers
        self.num_bases = num_bases
        self.V = nn.ParameterList([nn.Parameter(torch.randn(num_bases, dim, dim) / math.sqrt(dim)) for _ in range(layers)])
        self.coef = nn.ParameterList([nn.Parameter(torch.randn(R2, num_bases) / math.sqrt(num_bases)) for _ in range(layers)])
        self.W0 = nn.ModuleList([nn.Linear(dim, dim) for _ in range(layers)])
        self.drop = nn.Dropout(dropout)
        self.edge_drop = edge_drop
        h, r, t = train_triples[:, 0], train_triples[:, 1], train_triples[:, 2]
        R = R2 // 2
        # message u -> v with relation r: src=h,dst=t,rel=r ; inverse src=t,dst=h,rel=r+R
        self.register_buffer("src", torch.cat([h, t]))
        self.register_buffer("dst", torch.cat([t, h]))
        self.register_buffer("rel", torch.cat([r, r + R]))

    def _encode(self):
        src, dst, rel = self.src, self.dst, self.rel
        if self.training and self.edge_drop > 0:
            keep = torch.rand(len(src), device=src.device) >= self.edge_drop
            src, dst, rel = src[keep], dst[keep], rel[keep]
        # c_{i,r}: in-degree of dst under relation r
        key = dst * self.R2 + rel
        uniq, inv, cnt = torch.unique(key, return_inverse=True, return_counts=True)
        norm = (1.0 / cnt.float())[inv]
        x = self.E
        for l in range(self.layers):
            W = torch.einsum("rb,bij->rij", self.coef[l], self.V[l])            # [R2, d, d]
            out = self.W0[l](x)
            for rr in torch.unique(rel).tolist():
                m = rel == rr
                s_, d_, n_ = src[m], dst[m], norm[m].unsqueeze(1)

                def msg(x, Wr, s_=s_, d_=d_, n_=n_):
                    return torch.zeros_like(x).index_add_(0, d_, x[s_] * n_) @ Wr

                # checkpoint per relation: the [E_r, d] gathered messages are recomputed in backward
                out = out + (checkpoint(msg, x, W[rr], use_reentrant=False) if (self.training and self.N > 100_000) else msg(x, W[rr]))
            x = self.drop(F.relu(out)) if l < self.layers - 1 else out
        return x

    def prepare(self):
        return self._encode()

    def score_all(self, h, r, ctx=None):
        H = ctx if ctx is not None else self._encode()
        return (H[h] * self.Rel[r]) @ H.t()


MODELS = {
    "TransE": TransE, "TransR": TransR, "RotatE": RotatE,
    "DistMult": DistMult, "ComplEx": ComplEx, "Analogy": Analogy, "RESCAL": RESCAL,
    "ProjE": ProjE, "ConvE": ConvE, "RGCN": RGCN,
}
