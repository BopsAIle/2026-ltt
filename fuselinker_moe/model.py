"""Simplified Mixture-of-Experts Architecture (FuseLinker-MoE).

Three complementary experts unified by a query-conditioned MoE router:
  1. Inductive Semantic Expert (`Sem-ComplEx`): pure text + 1-branch Residual R-GCN
     representations (`H_sem`, `H_cold` when deg=0). Zero entity-ID parameters.
  2. Transductive Geometry Expert (`RotatE`): Euclidean complex rotation on
     `rot_proj(H_sem) + has_deg * E_rot` (immune to hub-norm explosion).
  3. Compact Graph-Path Expert (`Path-4Ch`): 4 Leave-Target-Out topological &
     text-homolog channels (`aa_2hop`, `ppr_sym`, `rel_collab`, `text_hom`).
"""
from __future__ import annotations

import math
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from fuselinker_moe.path_expert import CompactPathEngine, PathExpertScorer


def normalize_embedding_table(x, mode: str = "zscore") -> torch.Tensor:
    x = torch.as_tensor(x, dtype=torch.float32)
    if mode == "zscore":
        return (x - x.mean(dim=0, keepdim=True)) / (x.std(dim=0, keepdim=True) + 1e-6)
    if mode == "l2":
        return F.normalize(x, dim=-1)
    raise ValueError(f"Unknown input_norm mode: {mode!r}")


def complex_query(h_e: torch.Tensor, w_r: torch.Tensor) -> torch.Tensor:
    k = h_e.shape[-1] // 2
    hr, hi = h_e[:, :k], h_e[:, k:]
    rr, ri = w_r[:, :k], w_r[:, k:]
    return torch.cat([hr * rr - hi * ri, hr * ri + hi * rr], dim=-1)


def rotate_query(h_e: torch.Tensor, phase_r: torch.Tensor) -> torch.Tensor:
    k = h_e.shape[-1] // 2
    re, im = h_e[:, :k], h_e[:, k:]
    c, s = torch.cos(phase_r), torch.sin(phase_r)
    return torch.cat([re * c - im * s, re * s + im * c], dim=-1)


def fast_euclid_dist(q: torch.Tensor, H: torch.Tensor) -> torch.Tensor:
    q2 = q.pow(2).sum(dim=-1, keepdim=True)
    h2 = H.pow(2).sum(dim=-1).unsqueeze(0)
    d2 = (q2 + h2 - 2.0 * (q @ H.t())).clamp(min=1e-6)
    return torch.sqrt(d2)


class RelationGraph(nn.Module):
    """Precomputed compact per-relation CSR operators for low-VRAM full-graph R-GCN."""

    def __init__(self, num_nodes: int, num_rels: int, train_data: np.ndarray, device: torch.device | str):
        super().__init__()
        self.num_nodes = int(num_nodes)
        num_rels = int(num_rels)
        self.total_rels = num_rels * 2
        self.device = torch.device(device)

        tr = np.asarray(train_data, dtype=np.int64)
        src_orig, rel_orig, dst_orig = tr[:, 0], tr[:, 1], tr[:, 2]
        src_np = np.concatenate([src_orig, dst_orig])
        dst_np = np.concatenate([dst_orig, src_orig])
        rel_np = np.concatenate([rel_orig, rel_orig + num_rels])

        deg_total = np.bincount(dst_np, minlength=self.num_nodes).astype(np.float32)
        edge_norm_total = 1.0 / np.maximum(deg_total[dst_np], 1.0)

        pair_key = dst_np * self.total_rels + rel_np
        uniq_keys, inv, counts = np.unique(pair_key, return_inverse=True, return_counts=True)
        deg_r = counts[inv].astype(np.float32)
        uniq_dst = uniq_keys // self.total_rels
        k_dst = np.maximum(np.bincount(uniq_dst, minlength=self.num_nodes).astype(np.float32)[dst_np], 1.0)
        norm_blend = (0.5 / (k_dst * deg_r) + 0.5 * edge_norm_total).astype(np.float32)

        self.rel_specs = []
        for r in range(self.total_rels):
            mask = rel_np == r
            if not mask.any():
                self.rel_specs.append(None)
                continue
            u_dst, d_compact = np.unique(dst_np[mask], return_inverse=True)
            idx = torch.from_numpy(np.stack([d_compact, src_np[mask]], axis=0)).long().to(self.device)
            val = torch.from_numpy(norm_blend[mask]).float().to(self.device)
            sp = torch.sparse_coo_tensor(idx, val, (len(u_dst), self.num_nodes)).coalesce().to_sparse_csr()
            self.rel_specs.append((torch.from_numpy(u_dst).long().to(self.device), sp))


class ResidualRGCNLayer(nn.Module):
    def __init__(self, dim: int, num_rels2: int, num_bases: int = 32, dropout: float = 0.2):
        super().__init__()
        if dim % num_bases != 0:
            divs = [b for b in range(1, dim + 1) if dim % b == 0]
            num_bases = min(divs, key=lambda b: (abs(b - num_bases), -b))
        self.dim = dim
        self.num_bases = num_bases
        self.sub_dim = dim // num_bases
        self.rel_blocks = nn.Parameter(torch.empty(num_rels2, num_bases, self.sub_dim, self.sub_dim))
        nn.init.xavier_uniform_(self.rel_blocks.view(-1, self.sub_dim, self.sub_dim))
        self.loop_lin = nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(dim)

    def _apply_rel_group(self, specs_group, h: torch.Tensor, drop_edge: float) -> torch.Tensor:
        out = torch.zeros_like(h)
        for r, u_dst, sp in specs_group:
            agg_r = torch.sparse.mm(sp, h)
            if drop_edge > 0.0 and self.training:
                agg_r = F.dropout(agg_r, p=drop_edge, training=True)
            xr = agg_r.view(-1, self.num_bases, self.sub_dim)
            tr = torch.einsum("nbi,bio->nbo", xr, self.rel_blocks[r]).reshape(-1, self.dim)
            out.index_add_(0, u_dst, tr)
        return out

    def forward_graph(self, rg: RelationGraph, h: torch.Tensor, drop_edge: float = 0.0) -> torch.Tensor:
        out = self.loop_lin(self.drop(h))
        active = [(r, spec[0], spec[1]) for r, spec in enumerate(rg.rel_specs) if spec is not None]
        if self.training and torch.is_grad_enabled() and (h.shape[0] > 25000 or os.environ.get("FL_MOE_CKPT") == "1"):
            from torch.utils.checkpoint import checkpoint as _ckpt

            for i in range(0, len(active), 8):
                grp = active[i : i + 8]
                out = out + _ckpt(lambda x, _g=grp: self._apply_rel_group(_g, x, drop_edge), h, use_reentrant=False)
        else:
            out = out + self._apply_rel_group(active, h, drop_edge)
        return self.norm(h + F.gelu(out))

    def forward_cold(self, h_cold: torch.Tensor) -> torch.Tensor:
        return self.norm(h_cold + F.gelu(self.loop_lin(self.drop(h_cold))))


class FuseLinkerMoE(nn.Module):
    """Clean 3-Expert Mixture-of-Experts Link Predictor."""

    def __init__(
        self,
        num_nodes: int,
        num_rels: int,
        graphtext_embeddings: np.ndarray | torch.Tensor,
        name_embeddings: np.ndarray | torch.Tensor,
        train_degree: np.ndarray,
        rel_graph: RelationGraph,
        path_engine: CompactPathEngine,
        dim: int = 512,
        rgcn_layers: int = 2,
        num_bases: int = 32,
        dropout: float = 0.2,
        input_norm: str = "zscore",
        use_ind_expert: bool = True,
        use_rotate_expert: bool = True,
        fixed_router: bool = False,
        router_min: float = 0.30,
        homolog_impute: bool = True,
    ):
        super().__init__()
        assert dim % 2 == 0
        assert 0.0 <= router_min < 0.5
        assert use_ind_expert or use_rotate_expert, "At least one neural expert must be active."
        self.N = int(num_nodes)
        self.R = int(num_rels)
        self.R2 = self.R * 2
        self.dim = int(dim)
        self.input_norm = input_norm
        self.use_ind_expert = bool(use_ind_expert)
        self.use_rotate_expert = bool(use_rotate_expert)
        self.fixed_router = bool(fixed_router)
        self.router_min = float(router_min)
        self.rel_graph = rel_graph
        self.path_engine = path_engine
        self.path_active = False

        gt_norm = normalize_embedding_table(graphtext_embeddings, input_norm)
        nm_norm = normalize_embedding_table(name_embeddings, input_norm)
        self.graphtext_table = nn.Embedding.from_pretrained(gt_norm, freeze=True)
        self.name_table = nn.Embedding.from_pretrained(nm_norm, freeze=True)

        deg_t = torch.as_tensor(train_degree, dtype=torch.float32).view(-1, 1)
        self.register_buffer("train_deg", deg_t)
        self.register_buffer("has_deg", (deg_t > 0).float())
        self.register_buffer("gate_has_deg", (deg_t > 0).float(), persistent=False)
        self.register_buffer("log_deg", torch.log1p(deg_t))
        self.register_buffer("path_blend", torch.tensor(0.0))

        in_dim = gt_norm.shape[1]
        self.gt_proj = nn.Sequential(nn.Linear(in_dim, dim), nn.LayerNorm(dim), nn.Dropout(dropout))
        self.nm_proj = nn.Sequential(nn.Linear(in_dim, dim), nn.LayerNorm(dim), nn.Dropout(dropout))
        self.input_gate = nn.Linear(2 * dim, dim)
        nn.init.zeros_(self.input_gate.weight)
        nn.init.zeros_(self.input_gate.bias)

        # Single clean inductive GNN backbone
        self.rgcn_layers = nn.ModuleList(
            [ResidualRGCNLayer(dim, self.R2, num_bases=num_bases, dropout=dropout) for _ in range(rgcn_layers)]
        )
        self.sem_norm = nn.LayerNorm(dim)

        # Expert 1: Inductive Semantic Expert (ComplEx on H_sem / H_cold)
        self.W_rel_sem = nn.Parameter(torch.empty(self.R2, dim))
        nn.init.xavier_uniform_(self.W_rel_sem)

        # Expert 2: Transductive Geometry Expert (Euclidean RotatE on rot_proj(H_sem) + has_deg * E_rot)
        self.rot_proj = nn.Linear(dim, dim, bias=False)
        nn.init.orthogonal_(self.rot_proj.weight, gain=0.4)
        self.E_rot = nn.Parameter(torch.zeros(self.N, dim))
        nn.init.normal_(self.E_rot, mean=0.0, std=1e-3)
        self.phase_rel = nn.Parameter(torch.empty(self.R2, dim // 2).uniform_(-math.pi, math.pi))
        self.rot_raw_temp = nn.Parameter(torch.full((self.R2, 1), 1.8))

        # Query-Conditioned MoE Router over [Inductive Expert, Transductive RotatE Expert]
        router_dim = 32
        self.router_rel = nn.Embedding(self.R2, router_dim)
        self.router_mlp = nn.Sequential(
            nn.Linear(router_dim + 2, 32),
            nn.GELU(),
            nn.Linear(32, 2),
        )

        # Expert 3: Compact 4-Channel Graph-Path Expert
        self.path_scorer = PathExpertScorer(num_rels2=self.R2, homolog_impute=homolog_impute)

    @torch.no_grad()
    def set_graphtext_embeddings(self, raw_graphtext_embeddings, fold_has_deg: torch.Tensor | None = None):
        cache = getattr(self, "_gt_cache", None)
        if cache is None:
            cache = {}
            self._gt_cache = cache
        key = id(raw_graphtext_embeddings)
        if key not in cache:
            cache[key] = normalize_embedding_table(raw_graphtext_embeddings, self.input_norm)
        dev = self.graphtext_table.weight.device
        self.graphtext_table.weight.data.copy_(cache[key].to(dev, non_blocking=True))
        if fold_has_deg is not None:
            self.gate_has_deg.copy_(fold_has_deg.view(-1, 1).to(dev, non_blocking=True))
        else:
            self.gate_has_deg.copy_(self.has_deg)

    def set_path_active(self, active: bool, blend: float | None = None):
        self.path_active = bool(active)
        if blend is not None:
            self.path_blend.fill_(float(blend))

    def _encode_inputs(self) -> tuple[torch.Tensor, torch.Tensor]:
        g = self.gt_proj(self.graphtext_table.weight)
        t = self.nm_proj(self.name_table.weight)
        g_unit = F.normalize(g, dim=-1)
        t_unit = F.normalize(t, dim=-1)
        gamma = torch.sigmoid(self.input_gate(torch.cat([g_unit, t_unit], dim=-1))) * self.gate_has_deg
        scale_in = math.sqrt(self.dim)
        return (gamma * g_unit + (1.0 - gamma) * t_unit) * scale_in, t_unit * scale_in

    def prepare(self, drop_edge: float = 0.0) -> dict[str, torch.Tensor]:
        use_ckpt = self.training and torch.is_grad_enabled() and (self.N > 25000 or os.environ.get("FL_MOE_CKPT") == "1")
        if use_ckpt:
            from torch.utils.checkpoint import checkpoint as _ckpt

            z, z_cold = _ckpt(lambda _a: self._encode_inputs(), self.sem_norm.weight, use_reentrant=False)
        else:
            z, z_cold = self._encode_inputs()

        h_sem, h_cold = z, z_cold
        for layer in self.rgcn_layers:
            h_sem = layer.forward_graph(self.rel_graph, h_sem, drop_edge=drop_edge)
            h_cold = layer.forward_cold(h_cold)
        h_sem = self.sem_norm(h_sem + z)
        h_cold = self.sem_norm(h_cold + z_cold)

        h_rot_sem = self.rot_proj(h_sem)
        h_rot_cold = self.rot_proj(h_cold)
        h_rot_full = h_rot_sem + self.E_rot * self.has_deg
        return {
            "H_sem": h_sem,
            "H_cold": h_cold,
            "H_rot_full": h_rot_full,
            "H_rot_sem": h_rot_sem,
            "H_rot_cold": h_rot_cold,
        }

    def detach_context_with_live_id(self, base_ctx: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        hr_sem = base_ctx["H_rot_sem"].detach()
        return {
            "H_sem": base_ctx["H_sem"].detach(),
            "H_cold": base_ctx["H_cold"].detach(),
            "H_rot_sem": hr_sem,
            "H_rot_cold": base_ctx["H_rot_cold"].detach(),
            "H_rot_full": hr_sem + self.E_rot * self.has_deg,
        }

    def router_probs(
        self, q_e: torch.Tensor, q_r: torch.Tensor, cold_override_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        if not self.use_rotate_expert:
            return torch.cat([torch.ones((len(q_e), 1), device=q_e.device), torch.zeros((len(q_e), 1), device=q_e.device)], dim=-1)
        if not self.use_ind_expert:
            return torch.cat([torch.zeros((len(q_e), 1), device=q_e.device), torch.ones((len(q_e), 1), device=q_e.device)], dim=-1)
        if self.fixed_router:
            return torch.full((len(q_e), 2), 0.5, device=q_e.device)
        ld = self.log_deg[q_e]
        if cold_override_mask is not None:
            q_cold = cold_override_mask.view(-1)[q_e].bool()
            ld = torch.where(q_cold.unsqueeze(1), torch.zeros_like(ld), ld)
        is_cold = (ld == 0.0).float()
        feat = torch.cat([self.router_rel(q_r), ld, is_cold], dim=-1)
        # Bounded simplex [router_min, 1 - router_min] prevents expert collapse & gradient starvation
        span = 1.0 - 2.0 * self.router_min
        return self.router_min + span * torch.softmax(self.router_mlp(feat), dim=-1)

    def score_experts(
        self,
        q_e: torch.Tensor,
        q_r: torch.Tensor,
        ctx: dict[str, torch.Tensor],
        cold_override_mask: torch.Tensor | None = None,
        bypass_e_rot: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if cold_override_mask is not None:
            cm = cold_override_mask.view(-1, 1).bool()
            H_sem = torch.where(cm, ctx["H_cold"], ctx["H_sem"])
            H_rot = torch.where(cm, ctx["H_rot_cold"], ctx["H_rot_sem"] if bypass_e_rot else ctx["H_rot_full"])
        else:
            H_sem = ctx["H_sem"]
            H_rot = ctx["H_rot_sem"] if bypass_e_rot else ctx["H_rot_full"]

        if self.use_ind_expert:
            q_sem = complex_query(H_sem[q_e], self.W_rel_sem[q_r])
            s_ind = q_sem @ H_sem.t()
        else:
            s_ind = torch.zeros((len(q_e), self.N), dtype=H_sem.dtype, device=H_sem.device)

        if self.use_rotate_expert:
            q_rot = rotate_query(H_rot[q_e], self.phase_rel[q_r])
            tau_r = F.softplus(self.rot_raw_temp[q_r])
            s_rot = -tau_r * fast_euclid_dist(q_rot, H_rot)
        else:
            s_rot = torch.zeros((len(q_e), self.N), dtype=H_sem.dtype, device=H_sem.device)

        pi = self.router_probs(q_e, q_r, cold_override_mask=cold_override_mask)
        return s_ind, s_rot, pi

    def score_all(
        self,
        q_e: torch.Tensor,
        q_r: torch.Tensor,
        ctx: dict[str, torch.Tensor] | None = None,
        target_ans: torch.Tensor | None = None,
        cold_override_mask: torch.Tensor | None = None,
        bypass_e_rot: bool = False,
        detach_router: bool = False,
    ) -> torch.Tensor:
        if ctx is None:
            ctx = self.prepare(drop_edge=0.0)
        s_ind, s_rot, pi = self.score_experts(
            q_e, q_r, ctx, cold_override_mask=cold_override_mask, bypass_e_rot=bypass_e_rot
        )
        if detach_router:
            pi = pi.detach()
        # Rescaled convex MoE combination (scale x2 keeps temperature natural for cross-entropy)
        logits = 2.0 * (pi[:, 0:1] * s_ind + pi[:, 1:2] * s_rot)

        if self.path_active and float(self.path_blend) > 0.0:
            s_path = self.path_scorer(
                self.path_engine,
                q_e,
                q_r,
                target_ans=target_ans,
                cold_override_mask=cold_override_mask,
            )
            logits = logits + self.path_blend * s_path
        return logits

    def compute_batch_loss(
        self,
        ctx: dict[str, torch.Tensor],
        q_e: torch.Tensor,
        q_r: torch.Tensor,
        ans: torch.Tensor,
        label_smoothing: float = 0.05,
        lambda_cold: float = 0.20,
        lambda_bal: float = 0.25,
        cold_batch_cap: int = 128,
        chunk_size: int = 1024,
        bypass_e_rot: bool = False,
        detach_router: bool = False,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        B = len(q_e)
        dev = q_e.device

        if B <= chunk_size:
            logits = self.score_all(
                q_e, q_r, ctx=ctx, target_ans=ans, bypass_e_rot=bypass_e_rot, detach_router=detach_router
            )
            loss_main = F.cross_entropy(logits, ans, label_smoothing=label_smoothing)
        else:
            from torch.utils.checkpoint import checkpoint as _ckpt

            parts = []
            for st in range(0, B, chunk_size):
                ed = min(st + chunk_size, B)
                w_c = (ed - st) / B

                def _chunk_ce(qe_c, qr_c, ans_c, h_sem, h_rot, _w=w_c):
                    c_local = dict(ctx)
                    c_local["H_sem"] = h_sem
                    c_local["H_rot_sem" if bypass_e_rot else "H_rot_full"] = h_rot
                    lg = self.score_all(
                        qe_c, qr_c, ctx=c_local, target_ans=ans_c, bypass_e_rot=bypass_e_rot, detach_router=detach_router
                    )
                    return F.cross_entropy(lg, ans_c, label_smoothing=label_smoothing) * _w

                h_rot_key = "H_rot_sem" if bypass_e_rot else "H_rot_full"
                parts.append(
                    _ckpt(_chunk_ce, q_e[st:ed], q_r[st:ed], ans[st:ed], ctx["H_sem"], ctx[h_rot_key], use_reentrant=False)
                )
            loss_main = sum(parts)

        # Bilateral cold-start co-training (c2q + c2a)
        loss_cold = torch.zeros((), device=dev)
        if lambda_cold > 0.0:
            cb = min(B, int(cold_batch_cap))
            sub = torch.randperm(B, device=dev)[:cb] if cb < B else torch.arange(B, device=dev)
            qe_s, qr_s, ans_s = q_e[sub], q_r[sub], ans[sub]
            base_cold = (torch.rand(self.N, device=dev) < 0.15) | (self.has_deg.view(-1) == 0)

            if (self.N > 25000 or os.environ.get("FL_MOE_CKPT") == "1") and torch.is_grad_enabled():
                from torch.utils.checkpoint import checkpoint as _ckpt

                def _cold_ce(qe_c, qr_c, ans_c, cm_c, h_sem, h_cold, h_rot_full, h_rot_cold):
                    c_local = {"H_sem": h_sem, "H_cold": h_cold, "H_rot_full": h_rot_full, "H_rot_cold": h_rot_cold}
                    lg_c = self.score_all(qe_c, qr_c, ctx=c_local, target_ans=ans_c, cold_override_mask=cm_c)
                    return F.cross_entropy(lg_c, ans_c, label_smoothing=label_smoothing)

                cm_q = base_cold.clone()
                cm_q[qe_s] = True
                loss_cq = _ckpt(
                    _cold_ce, qe_s, qr_s, ans_s, cm_q,
                    ctx["H_sem"], ctx["H_cold"], ctx["H_rot_full"], ctx["H_rot_cold"],
                    use_reentrant=False,
                )

                cm_a = base_cold.clone()
                cm_a[ans_s] = True
                cm_a[qe_s] = self.has_deg.view(-1)[qe_s] == 0
                loss_ca = _ckpt(
                    _cold_ce, qe_s, qr_s, ans_s, cm_a,
                    ctx["H_sem"], ctx["H_cold"], ctx["H_rot_full"], ctx["H_rot_cold"],
                    use_reentrant=False,
                )
            else:
                cm_q = base_cold.clone()
                cm_q[qe_s] = True
                lq = self.score_all(qe_s, qr_s, ctx=ctx, target_ans=ans_s, cold_override_mask=cm_q)
                loss_cq = F.cross_entropy(lq, ans_s, label_smoothing=label_smoothing)

                cm_a = base_cold.clone()
                cm_a[ans_s] = True
                cm_a[qe_s] = self.has_deg.view(-1)[qe_s] == 0
                la = self.score_all(qe_s, qr_s, ctx=ctx, target_ans=ans_s, cold_override_mask=cm_a)
                loss_ca = F.cross_entropy(la, ans_s, label_smoothing=label_smoothing)
            loss_cold = 0.5 * (loss_cq + loss_ca)

        # Router KL-balance regularization toward uniform (0.5, 0.5) to prevent E_rot memorization collapse
        if (
            lambda_bal > 0.0
            and not detach_router
            and not self.fixed_router
            and self.use_ind_expert
            and self.use_rotate_expert
        ):
            pi_b = self.router_probs(q_e, q_r)
            loss_bal = lambda_bal * (
                pi_b[:, 0] * torch.log(2.0 * pi_b[:, 0]) + pi_b[:, 1] * torch.log(2.0 * pi_b[:, 1])
            ).mean()
        else:
            loss_bal = torch.zeros((), device=dev)

        # Gentle L2 regularization on transductive E_rot to prevent hub overfitting
        if self.use_rotate_expert:
            loss_reg = 1e-4 * (self.E_rot[q_e].pow(2).sum(dim=-1).mean() + self.E_rot[ans].pow(2).sum(dim=-1).mean())
        else:
            loss_reg = torch.zeros((), device=dev)

        total = loss_main + loss_reg + lambda_cold * loss_cold + loss_bal
        return total, {"total": float(total.detach()), "main": float(loss_main.detach())}

    def sparse_parameters(self) -> list[nn.Parameter]:
        return [self.E_rot, self.W_rel_sem, self.phase_rel]

    def neural_parameters(self) -> list[nn.Parameter]:
        excl = {id(p) for p in (self.sparse_parameters() + list(self.path_scorer.parameters()))}
        return [p for p in self.parameters() if p.requires_grad and id(p) not in excl]

    def path_parameters(self) -> list[nn.Parameter]:
        return list(self.path_scorer.parameters())
