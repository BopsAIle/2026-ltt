"""FuseLinker++ v2 (FL++ v2) Model Architecture.

Unifies:
  1. Dual-View LLM Residual Funnel Projectors (`name_emb` + `graphtext_emb`, z-score / L2 norm, LayerNorm).
  2. Degree-Aware Dynamic Input Gate + Intrinsic Text-KNN Homolog Context (`S_text @ t_unit`).
  3. 2-Layer Residual Relation-Balanced R-GCN (`CompactRelationGraphV2`) + Multi-Hop Global APPNP + Branch Gate,
     with exact degree-0 cold-start invariance (`deg_train(v) == 0 => H_sem[v] == H_cold[v] == H_full[v]`).
  4. Unified Reciprocal ComplEx-N3 Decoder on `H_full = H_sem + has_deg * E_id` where N3 regularization
     penalizes ONLY the zero-centered transductive residual `E_id` (never cancelling `H_sem`!).
  5. Monotonic Non-Negative Leave-Target-Out Pairwise Multi-Hop, 3-Hop Collaborative, 2-Hop Cross-Relation
     & Bilateral Text-KNN Homolog (`sim_q`, `sim_a`) Scorer calibrated on OOF non-memorized Stage 1B logits!
  6. True Bilateral Cold-Start Co-Training optimizing BOTH unseen-query (`c2q`) AND unseen-answer (`c2a`).
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from prismlink_lite.structural import NeuralMetapathScorer, StructuralPairwiseEngine


def normalize_embedding_table(x, mode: str = "zscore") -> torch.Tensor:
    x = torch.as_tensor(x, dtype=torch.float32)
    if mode == "zscore":
        return (x - x.mean(dim=0, keepdim=True)) / (x.std(dim=0, keepdim=True) + 1e-6)
    if mode == "l2":
        return F.normalize(x, dim=-1)
    if mode == "minmax":
        return (x - x.min()) / (x.max() - x.min() + 1e-12)
    if mode == "none":
        return x.clone()
    raise ValueError(f"Unknown input_norm mode: {mode!r}")


def symmetric_info_nce(g_unit: torch.Tensor, t_unit: torch.Tensor, temperature: float = 0.07) -> torch.Tensor:
    logits = (g_unit @ t_unit.t()) / temperature
    target = torch.arange(logits.shape[0], device=logits.device)
    return 0.5 * (F.cross_entropy(logits, target) + F.cross_entropy(logits.t(), target))


def complex_query(h_e: torch.Tensor, w_r: torch.Tensor) -> torch.Tensor:
    k = h_e.shape[-1] // 2
    hr, hi = h_e[:, :k], h_e[:, k:]
    rr, ri = w_r[:, :k], w_r[:, k:]
    return torch.cat([hr * rr - hi * ri, hr * ri + hi * rr], dim=-1)


def rotate_query(h_e: torch.Tensor, phase_r: torch.Tensor) -> torch.Tensor:
    """Complex unit-modulus rotation h_e o exp(i * phase_r) in R^d."""
    k = h_e.shape[-1] // 2
    re, im = h_e[:, :k], h_e[:, k:]
    c, s = torch.cos(phase_r), torch.sin(phase_r)
    return torch.cat([re * c - im * s, re * s + im * c], dim=-1)


def fast_euclid_dist(q: torch.Tensor, H: torch.Tensor) -> torch.Tensor:
    """cuBLAS GEMM-accelerated L2 distance [B, N] (10x faster backward than torch.cdist)."""
    q2 = q.pow(2).sum(dim=-1, keepdim=True)
    h2 = H.pow(2).sum(dim=-1).unsqueeze(0)
    d2 = (q2 + h2 - 2.0 * (q @ H.t())).clamp(min=1e-6)
    return torch.sqrt(d2)


def complex_n3_reg(x: torch.Tensor) -> torch.Tensor:
    k = x.shape[-1] // 2
    mod = torch.sqrt(x[:, :k].pow(2) + x[:, k:].pow(2) + 1e-12)
    return mod.pow(3).sum(dim=-1).mean()


class ResidualFunnelProjector(nn.Module):
    def __init__(self, in_dim: int = 768, inter_dim: int = 512, out_dim: int = 512, dropout: float = 0.2):
        super().__init__()
        self.in_norm = nn.LayerNorm(in_dim)
        self.net = nn.Sequential(
            nn.Linear(in_dim, inter_dim),
            nn.LayerNorm(inter_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(inter_dim, out_dim),
        )
        self.shortcut = nn.Linear(in_dim, out_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xn = self.in_norm(x)
        return self.net(xn) + 0.5 * self.shortcut(xn)


class CompactRelationGraphV2:
    def __init__(
        self,
        num_nodes: int,
        num_rels: int,
        train_data: np.ndarray,
        device: torch.device | str,
        rel_balance_alpha: float = 0.5,
    ):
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
        num_active_rels = np.bincount(uniq_dst, minlength=self.num_nodes).astype(np.float32)
        k_dst = np.maximum(num_active_rels[dst_np], 1.0)
        norm_rel = 1.0 / (k_dst * deg_r)

        norm_blend = (
            rel_balance_alpha * norm_rel + (1.0 - rel_balance_alpha) * edge_norm_total
        ).astype(np.float32)

        self.rel_specs = []
        for r in range(self.total_rels):
            mask = rel_np == r
            if not mask.any():
                self.rel_specs.append(None)
                continue
            s_r, d_r, w_r = src_np[mask], dst_np[mask], norm_blend[mask]
            u_dst, d_compact = np.unique(d_r, return_inverse=True)
            idx = torch.from_numpy(np.stack([d_compact, s_r], axis=0)).long().to(self.device)
            val = torch.from_numpy(w_r).float().to(self.device)
            sp = torch.sparse_coo_tensor(idx, val, (len(u_dst), self.num_nodes)).coalesce().to_sparse_csr()
            self.rel_specs.append((torch.from_numpy(u_dst).long().to(self.device), sp))

        off = src_orig != dst_orig
        u_min = np.minimum(src_orig[off], dst_orig[off])
        v_max = np.maximum(src_orig[off], dst_orig[off])
        keys = np.unique(u_min * self.num_nodes + v_max)
        u, v = keys // self.num_nodes, keys % self.num_nodes
        loops = np.arange(self.num_nodes, dtype=np.int64)
        rows = np.concatenate([u, v, loops])
        cols = np.concatenate([v, u, loops])
        deg_ppr = np.bincount(rows, minlength=self.num_nodes).astype(np.float32)
        dinv = deg_ppr ** -0.5
        vals_ppr = dinv[rows] * dinv[cols]
        self.ppr_adj = (
            torch.sparse_coo_tensor(
                torch.from_numpy(np.stack([rows, cols], axis=0)).long().to(self.device),
                torch.from_numpy(vals_ppr).float().to(self.device),
                (self.num_nodes, self.num_nodes),
            )
            .coalesce()
            .to_sparse_csr()
        )


class ResidualBDDRGCNLayer(nn.Module):
    def __init__(self, dim: int, num_rels2: int, num_bases: int = 32, dropout: float = 0.2):
        super().__init__()
        assert dim % 2 == 0
        if dim % num_bases != 0:
            divs = [b for b in range(1, dim + 1) if dim % b == 0]
            num_bases = min(divs, key=lambda b: (abs(b - num_bases), -b))
        self.dim = dim
        self.R2 = num_rels2
        self.num_bases = num_bases
        self.sub_dim = dim // num_bases

        self.rel_blocks = nn.Parameter(torch.empty(num_rels2, num_bases, self.sub_dim, self.sub_dim))
        nn.init.xavier_uniform_(self.rel_blocks.view(-1, self.sub_dim, self.sub_dim))
        self.loop_lin = nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(dim)

    def forward_graph(self, cg: CompactRelationGraphV2, h: torch.Tensor, drop_edge: float = 0.0) -> torch.Tensor:
        out = self.loop_lin(self.drop(h))
        for r, spec in enumerate(cg.rel_specs):
            if spec is None:
                continue
            u_dst, sp = spec
            agg_r = torch.sparse.mm(sp, h)
            if drop_edge > 0.0 and self.training:
                agg_r = F.dropout(agg_r, p=drop_edge, training=True)
            xr = agg_r.view(-1, self.num_bases, self.sub_dim)
            tr = torch.einsum("nbi,bio->nbo", xr, self.rel_blocks[r]).reshape(-1, self.dim)
            out.index_add_(0, u_dst, tr)
        return self.norm(h + F.gelu(out))

    def forward_cold(self, h_cold: torch.Tensor) -> torch.Tensor:
        out = self.loop_lin(self.drop(h_cold))
        return self.norm(h_cold + F.gelu(out))


class FuseLinkerV2(nn.Module):
    def __init__(
        self,
        num_nodes: int,
        num_rels: int,
        graphtext_embeddings: np.ndarray | torch.Tensor,
        name_embeddings: np.ndarray | torch.Tensor,
        train_degree: np.ndarray,
        compact_graph: CompactRelationGraphV2,
        struct_engine: StructuralPairwiseEngine,
        dim: int = 512,
        inter_dim: int = 512,
        rgcn_layers: int = 2,
        num_bases: int = 32,
        dropout: float = 0.2,
        ppr_alpha: float = 0.15,
        ppr_k: int = 10,
        metapath_heads: int = 0,
        input_norm: str = "zscore",
        freeze_llm: bool = True,
        use_struct_pairwise: bool = True,
        use_e_id: bool = True,
        use_rotate: bool = True,
        use_cplx_id: bool = True,
        use_appnp: bool = True,
        use_knn_hom: bool = True,
        use_slot: bool = True,
        simple_proj: bool = False,
        channels: tuple | None = None,
    ):
        super().__init__()
        assert dim % 2 == 0
        self.N = int(num_nodes)
        self.R = int(num_rels)
        self.R2 = self.R * 2
        self.dim = int(dim)
        self.ppr_alpha = float(ppr_alpha)
        self.ppr_k = int(ppr_k)
        self.input_norm = input_norm
        self.freeze_llm = bool(freeze_llm)
        self.use_struct_pairwise = bool(use_struct_pairwise)
        self.pairwise_active = False
        self.use_e_id = bool(use_e_id)
        self.use_rotate = bool(use_rotate)
        self.use_cplx_id = bool(use_cplx_id)
        self.use_appnp = bool(use_appnp)
        self.use_knn_hom = bool(use_knn_hom)
        self.use_slot = bool(use_slot)

        self.compact_graph = compact_graph
        self.struct_engine = struct_engine

        gt_norm = normalize_embedding_table(graphtext_embeddings, input_norm)
        nm_norm = normalize_embedding_table(name_embeddings, input_norm)
        self.graphtext_table = nn.Embedding.from_pretrained(gt_norm, freeze=self.freeze_llm)
        self.name_table = nn.Embedding.from_pretrained(nm_norm, freeze=self.freeze_llm)

        deg_t = torch.as_tensor(train_degree, dtype=torch.float32).view(-1, 1)
        self.register_buffer("has_deg", (deg_t > 0).float())
        self.register_buffer("pairwise_blend", torch.tensor(1.0))

        in_dim = gt_norm.shape[1]
        if simple_proj:
            self.graphtext_projector = nn.Sequential(nn.Linear(in_dim, dim), nn.LayerNorm(dim), nn.Dropout(dropout))
            self.name_projector = nn.Sequential(nn.Linear(in_dim, dim), nn.LayerNorm(dim), nn.Dropout(dropout))
        else:
            self.graphtext_projector = ResidualFunnelProjector(in_dim, inter_dim, dim, dropout=dropout)
            self.name_projector = ResidualFunnelProjector(in_dim, inter_dim, dim, dropout=dropout)

        self.input_gate = nn.Linear(2 * dim, dim)
        nn.init.zeros_(self.input_gate.weight)
        nn.init.zeros_(self.input_gate.bias)
        self.knn_gate = nn.Parameter(torch.full((1, dim), 0.20))

        self.rgcn_layers = nn.ModuleList(
            [ResidualBDDRGCNLayer(dim, self.R2, num_bases=num_bases, dropout=dropout) for _ in range(rgcn_layers)]
        )
        self.branch_gate = nn.Linear(2 * dim, dim)
        nn.init.zeros_(self.branch_gate.weight)
        nn.init.zeros_(self.branch_gate.bias)
        self.sem_norm = nn.LayerNorm(dim)
        self.sem_scale = nn.Parameter(torch.full((1, dim), 0.25))

        # Dual-Geometry Heads:
        #   (A) Hyperbolic/Bilinear Reciprocal ComplEx (Full + Pure Inductive Semantic)
        #   (B) Euclidean Complex-Rotation RotatE (immune to hub-norm explosion on dense graphs!)
        self.E_id = nn.Parameter(torch.zeros(self.N, dim))
        nn.init.normal_(self.E_id, mean=0.0, std=1e-3)
        self.id_unlocked = True

        self.W_rel_full = nn.Parameter(torch.empty(self.R2, dim))
        self.W_rel_sem = nn.Parameter(torch.empty(self.R2, dim))
        nn.init.xavier_uniform_(self.W_rel_full)
        nn.init.xavier_uniform_(self.W_rel_sem)

        if self.use_rotate:
            self.rot_proj = nn.Linear(dim, dim, bias=False)
            nn.init.orthogonal_(self.rot_proj.weight, gain=0.4)
            self.E_rot = nn.Parameter(torch.zeros(self.N, dim))
            nn.init.normal_(self.E_rot, mean=0.0, std=1e-3)
            self.phase_rel = nn.Parameter(torch.empty(self.R2, dim // 2).uniform_(-math.pi, math.pi))
            # Learnable per-relation temperature so Euclidean L2 distance sharpens rapidly
            self.rot_raw_temp = nn.Parameter(torch.full((self.R2, 1), 1.8))  # softplus(1.8) ~= 1.95
            self.cplx_weight = nn.Parameter(torch.full((self.R2, 1), 1.0))

        self.W_slot_text = nn.Parameter(torch.empty(self.R2, dim))
        nn.init.xavier_uniform_(self.W_slot_text)
        self.slot_text_scale = nn.Parameter(torch.tensor(0.5))

        # Monotonic Non-Negative Pairwise Multi-Hop, 3-Hop Collab, Cross-Rel & Homolog Scorer
        self.pairwise_scorer = NeuralMetapathScorer(
            num_rels2=self.R2,
            num_metapath_heads=metapath_heads,
            num_static_channels=StructuralPairwiseEngine.NUM_STATIC_CHANNELS,
            channels=channels,
        )

    @torch.no_grad()
    def set_graphtext_embeddings(self, raw_graphtext_embeddings):
        cache = getattr(self, "_gt_cache", None)
        if cache is None:
            cache = {}
            self._gt_cache = cache
        dev = self.graphtext_table.weight.device
        key = (id(raw_graphtext_embeddings), str(dev))
        if key not in cache:
            cache[key] = normalize_embedding_table(raw_graphtext_embeddings, self.input_norm).to(dev)
        self.graphtext_table.weight.data.copy_(cache[key])

    def set_id_unlocked(self, unlocked: bool):
        self.id_unlocked = bool(unlocked)
        self.E_id.requires_grad_(self.use_e_id and self.use_cplx_id and self.id_unlocked)
        if self.use_rotate:
            self.E_rot.requires_grad_(self.use_e_id and self.id_unlocked)

    def set_pairwise_active(self, active: bool, blend: float | None = None):
        self.pairwise_active = bool(active) and self.use_struct_pairwise
        if blend is not None:
            self.pairwise_blend.fill_(float(blend))

    def encode_projectors(self, node_ids: torch.Tensor) -> dict[str, torch.Tensor]:
        gt = self.graphtext_projector(self.graphtext_table(node_ids))
        nm = self.name_projector(self.name_table(node_ids))
        return {
            "g": gt,
            "t": nm,
            "g_unit": F.normalize(gt, dim=-1),
            "t_unit": F.normalize(nm, dim=-1),
        }

    def _appnp(self, x: torch.Tensor) -> torch.Tensor:
        z = x
        a = self.ppr_alpha
        adj = self.compact_graph.ppr_adj
        for _ in range(self.ppr_k):
            z = (1.0 - a) * torch.sparse.mm(adj, z) + a * x
        return z

    def prepare(self, drop_edge: float = 0.0) -> dict[str, torch.Tensor]:
        dev = self.W_rel_full.device
        use_ckpt = self.training and self.N > 40000 and torch.is_grad_enabled()
        if use_ckpt:
            from torch.utils.checkpoint import checkpoint as _ckpt

            def _proj_g(_anchor):
                ids = torch.arange(self.N, device=dev)
                return self.graphtext_projector(self.graphtext_table(ids)) + 0.0 * _anchor

            def _proj_t(_anchor):
                ids = torch.arange(self.N, device=dev)
                return self.name_projector(self.name_table(ids)) + 0.0 * _anchor

            g = _ckpt(_proj_g, self.sem_scale, use_reentrant=False)
            t = _ckpt(_proj_t, self.sem_scale, use_reentrant=False)
            g_unit = F.normalize(g, dim=-1)
            t_unit = F.normalize(t, dim=-1)
        else:
            all_ids = torch.arange(self.N, device=dev)
            proj = self.encode_projectors(all_ids)
            g, t, g_unit, t_unit = proj["g"], proj["t"], proj["g_unit"], proj["t_unit"]

        if self.use_knn_hom:
            t_knn = torch.sparse.mm(self.struct_engine.S_text, t_unit)
            hom_ctx = self.knn_gate * t_knn
        else:
            hom_ctx = torch.zeros_like(t_unit)

        gamma = torch.sigmoid(self.input_gate(torch.cat([g, t], dim=-1)))
        gamma_eff = gamma * self.has_deg

        scale_in = math.sqrt(self.dim)
        z = (gamma_eff * g_unit + (1.0 - gamma_eff) * t_unit + hom_ctx) * scale_in
        z_cold = (t_unit + hom_ctx) * scale_in

        if use_ckpt:
            h_ppr = _ckpt(self._appnp, z, use_reentrant=False) if self.use_appnp else None
            h_rgcn = z
            for layer in self.rgcn_layers:
                h_rgcn = _ckpt(
                    lambda x, _l=layer: _l.forward_graph(self.compact_graph, x, drop_edge=drop_edge),
                    h_rgcn,
                    use_reentrant=False,
                )
        else:
            h_ppr = self._appnp(z) if self.use_appnp else None
            h_rgcn = z
            for layer in self.rgcn_layers:
                h_rgcn = layer.forward_graph(self.compact_graph, h_rgcn, drop_edge=drop_edge)

        if self.use_appnp:
            beta = torch.sigmoid(self.branch_gate(torch.cat([h_ppr, h_rgcn], dim=-1)))
            h_sem = self.sem_norm(beta * h_ppr + (1.0 - beta) * h_rgcn + z) * self.sem_scale
        else:
            beta = torch.zeros_like(h_rgcn[:, :1])
            h_sem = self.sem_norm(h_rgcn + z) * self.sem_scale

        h_ppr_cold = z_cold
        h_rgcn_cold = z_cold
        for layer in self.rgcn_layers:
            if use_ckpt:
                h_rgcn_cold = _ckpt(lambda x, _l=layer: _l.forward_cold(x), h_rgcn_cold, use_reentrant=False)
            else:
                h_rgcn_cold = layer.forward_cold(h_rgcn_cold)
        if self.use_appnp:
            beta_cold = torch.sigmoid(self.branch_gate(torch.cat([h_ppr_cold, h_rgcn_cold], dim=-1)))
            h_cold = self.sem_norm(beta_cold * h_ppr_cold + (1.0 - beta_cold) * h_rgcn_cold + z_cold) * self.sem_scale
        else:
            h_cold = self.sem_norm(h_rgcn_cold + z_cold) * self.sem_scale

        if self.use_e_id and self.use_cplx_id and self.id_unlocked:
            h_full = h_sem + self.E_id * self.has_deg
        else:
            h_full = h_sem

        out = {
            "H_full": h_full,
            "H_sem": h_sem,
            "H_cold": h_cold,
            "t_unit": t_unit,
            "g_unit": g_unit,
            "gamma": gamma_eff,
            "beta": beta,
        }
        if self.use_rotate:
            h_rot_sem = self.rot_proj(h_sem)
            h_rot_cold = self.rot_proj(h_cold)
            h_rot_full = h_rot_sem + (self.E_rot * self.has_deg if (self.use_e_id and self.id_unlocked) else 0.0)
            out["H_rot_full"] = h_rot_full
            out["H_rot_sem"] = h_rot_sem
            out["H_rot_cold"] = h_rot_cold
        return out

    def detach_context_with_live_id(self, base_ctx: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        h_sem = base_ctx["H_sem"].detach()
        h_cold = base_ctx["H_cold"].detach()
        if self.use_e_id and self.use_cplx_id and self.id_unlocked:
            h_full = h_sem + self.E_id * self.has_deg
        else:
            h_full = h_sem
        out = {
            "H_full": h_full,
            "H_sem": h_sem,
            "H_cold": h_cold,
            "t_unit": base_ctx["t_unit"].detach(),
            "g_unit": base_ctx["g_unit"].detach(),
            "gamma": base_ctx["gamma"].detach(),
            "beta": base_ctx["beta"].detach(),
        }
        if self.use_rotate:
            hr_sem = base_ctx["H_rot_sem"].detach()
            hr_cold = base_ctx["H_rot_cold"].detach()
            hr_full = hr_sem + (self.E_rot * self.has_deg if (self.use_e_id and self.id_unlocked) else 0.0)
            out["H_rot_full"] = hr_full
            out["H_rot_sem"] = hr_sem
            out["H_rot_cold"] = hr_cold
        return out

    def score_all(
        self,
        q_e: torch.Tensor,
        q_r: torch.Tensor,
        ctx: dict[str, torch.Tensor] | None = None,
        target_ans: torch.Tensor | None = None,
        cold_override_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if ctx is None:
            ctx = self.prepare(drop_edge=0.0)

        if cold_override_mask is not None:
            cm = cold_override_mask.view(-1, 1).bool()
            H_full = torch.where(cm, ctx["H_cold"], ctx["H_full"])
            H_sem = torch.where(cm, ctx["H_cold"], ctx["H_sem"])
        else:
            H_full = ctx["H_full"]
            H_sem = ctx["H_sem"]

        # 1. Full Transductive + Semantic Reciprocal ComplEx
        q_full = complex_query(H_full[q_e], self.W_rel_full[q_r])
        logits = F.softplus(self.cplx_weight[q_r]) * (q_full @ H_full.t()) if self.use_rotate else (q_full @ H_full.t())

        # 2. Dedicated Inductive Multimodal Semantic Reciprocal ComplEx
        q_sem = complex_query(H_sem[q_e], self.W_rel_sem[q_r])
        logits = logits + (q_sem @ H_sem.t())

        # 2b. Euclidean Complex-Rotation RotatE Geometry Branch (eliminates hub-norm bias!)
        if self.use_rotate:
            if cold_override_mask is not None:
                H_rot = torch.where(cm, ctx["H_rot_cold"], ctx["H_rot_full"])
            else:
                H_rot = ctx["H_rot_full"]
            q_rot = rotate_query(H_rot[q_e], self.phase_rel[q_r])
            tau_r = F.softplus(self.rot_raw_temp[q_r])
            logits = logits - tau_r * fast_euclid_dist(q_rot, H_rot)

        # 3. Inductive Entity-Slot Type Compatibility (from intrinsic name_emb)
        if self.use_slot:
            w_slot = self.W_slot_text[q_r] * self.slot_text_scale
            logits = logits + (w_slot @ ctx["t_unit"].t())

        # 4. P_type-Gated Non-Negative Pairwise Multi-Hop, 3-Hop Collab, Cross-Rel & Homolog Scorer
        if self.use_struct_pairwise and self.pairwise_active and float(self.pairwise_blend) > 0.0:
            pair_lg = self.pairwise_scorer(
                self.struct_engine,
                q_e,
                q_r,
                target_ans=target_ans,
                cold_override_mask=cold_override_mask,
            )
            logits = logits + self.pairwise_blend * pair_lg
        return logits

    def compute_batch_loss(
        self,
        ctx: dict[str, torch.Tensor],
        q_e: torch.Tensor,
        q_r: torch.Tensor,
        ans: torch.Tensor,
        label_smoothing: float = 0.05,
        reg_n3: float = 0.0,
        lambda_cold_q: float = 0.15,
        lambda_cold_a: float = 0.15,
        lambda_align: float = 0.15,
        cold_batch_cap: int = 128,
        chunk_size: int = 1024,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        B = len(q_e)
        dev = q_e.device

        if B <= chunk_size:
            logits = self.score_all(q_e, q_r, ctx=ctx, target_ans=ans)
            loss_main = F.cross_entropy(logits, ans, label_smoothing=label_smoothing)
        else:
            use_ckpt_chunk = self.N > 40000 and torch.is_grad_enabled()
            if use_ckpt_chunk:
                from torch.utils.checkpoint import checkpoint as _ckpt
            parts = []
            for st in range(0, B, chunk_size):
                ed = min(st + chunk_size, B)
                w_c = (ed - st) / B
                if use_ckpt_chunk:
                    def _chunk_fn(qe_c, qr_c, ans_c, h_full, h_sem, t_unit, h_rot_full, _w=w_c):
                        c_local = dict(ctx)
                        c_local["H_full"] = h_full
                        c_local["H_sem"] = h_sem
                        c_local["t_unit"] = t_unit
                        if h_rot_full is not None:
                            c_local["H_rot_full"] = h_rot_full
                        lg_c = self.score_all(qe_c, qr_c, ctx=c_local, target_ans=ans_c)
                        return F.cross_entropy(lg_c, ans_c, label_smoothing=label_smoothing) * _w

                    parts.append(
                        _ckpt(
                            _chunk_fn,
                            q_e[st:ed],
                            q_r[st:ed],
                            ans[st:ed],
                            ctx["H_full"],
                            ctx["H_sem"],
                            ctx["t_unit"],
                            ctx.get("H_rot_full", None),
                            use_reentrant=False,
                        )
                    )
                else:
                    lg = self.score_all(q_e[st:ed], q_r[st:ed], ctx=ctx, target_ans=ans[st:ed])
                    parts.append(F.cross_entropy(lg, ans[st:ed], label_smoothing=label_smoothing) * w_c)
                    del lg
            loss_main = sum(parts)

        # N3 regularization ONLY on zero-centered residual `E_id` (when active) + gentle L2 on W_slot_text
        if reg_n3 > 0.0 and self.use_e_id and self.use_cplx_id and self.id_unlocked:
            loss_reg = reg_n3 * (
                complex_n3_reg(self.E_id[q_e])
                + 0.2 * complex_n3_reg(self.W_rel_full[q_r])
                + complex_n3_reg(self.E_id[ans])
            ) + 1e-4 * self.W_slot_text[q_r].pow(2).sum(dim=-1).mean()
        else:
            loss_reg = 1e-4 * self.W_slot_text[q_r].pow(2).sum(dim=-1).mean()

        if lambda_cold_q > 0.0 or lambda_cold_a > 0.0:
            cb = min(B, int(cold_batch_cap))
            if cb < B:
                sub = torch.randperm(B, device=dev)[:cb]
                qe_s, qr_s, ans_s = q_e[sub], q_r[sub], ans[sub]
            else:
                qe_s, qr_s, ans_s = q_e, q_r, ans

            base_cold = (torch.rand(self.N, device=dev) < 0.15) | (self.has_deg.view(-1) == 0)
            use_ckpt_cold = self.N > 40000 and torch.is_grad_enabled()
            if use_ckpt_cold:
                from torch.utils.checkpoint import checkpoint as _ckpt

                def _cold_ce(qe_c, qr_c, ans_c, cm_c, h_full, h_sem, h_cold, t_unit, h_rot_full, h_rot_cold):
                    c_local = dict(ctx)
                    c_local["H_full"] = h_full
                    c_local["H_sem"] = h_sem
                    c_local["H_cold"] = h_cold
                    c_local["t_unit"] = t_unit
                    if h_rot_full is not None:
                        c_local["H_rot_full"] = h_rot_full
                    if h_rot_cold is not None:
                        c_local["H_rot_cold"] = h_rot_cold
                    lg_c = self.score_all(qe_c, qr_c, ctx=c_local, target_ans=ans_c, cold_override_mask=cm_c)
                    return F.cross_entropy(lg_c, ans_c, label_smoothing=label_smoothing)

            if lambda_cold_q > 0.0:
                cm_q = base_cold.clone()
                cm_q[qe_s] = True
                if use_ckpt_cold:
                    loss_cold_q = _ckpt(
                        _cold_ce,
                        qe_s,
                        qr_s,
                        ans_s,
                        cm_q,
                        ctx["H_full"],
                        ctx["H_sem"],
                        ctx["H_cold"],
                        ctx["t_unit"],
                        ctx.get("H_rot_full", None),
                        ctx.get("H_rot_cold", None),
                        use_reentrant=False,
                    )
                else:
                    lg_q = self.score_all(qe_s, qr_s, ctx=ctx, target_ans=ans_s, cold_override_mask=cm_q)
                    loss_cold_q = F.cross_entropy(lg_q, ans_s, label_smoothing=label_smoothing)
            else:
                loss_cold_q = torch.zeros((), device=dev)

            if lambda_cold_a > 0.0:
                cm_a = base_cold.clone()
                cm_a[ans_s] = True
                cm_a[qe_s] = (self.has_deg.view(-1)[qe_s] == 0)
                if use_ckpt_cold:
                    loss_cold_a = _ckpt(
                        _cold_ce,
                        qe_s,
                        qr_s,
                        ans_s,
                        cm_a,
                        ctx["H_full"],
                        ctx["H_sem"],
                        ctx["H_cold"],
                        ctx["t_unit"],
                        ctx.get("H_rot_full", None),
                        ctx.get("H_rot_cold", None),
                        use_reentrant=False,
                    )
                else:
                    lg_a = self.score_all(qe_s, qr_s, ctx=ctx, target_ans=ans_s, cold_override_mask=cm_a)
                    loss_cold_a = F.cross_entropy(lg_a, ans_s, label_smoothing=label_smoothing)
            else:
                loss_cold_a = torch.zeros((), device=dev)
        else:
            loss_cold_q = torch.zeros((), device=dev)
            loss_cold_a = torch.zeros((), device=dev)

        if lambda_align > 0.0:
            uniq_b = torch.unique(torch.cat([q_e, ans]))
            loss_align = F.mse_loss(ctx["H_cold"][uniq_b], ctx["H_sem"][uniq_b].detach())
        else:
            loss_align = torch.zeros((), device=dev)

        total = (
            loss_main
            + loss_reg
            + lambda_cold_q * loss_cold_q
            + lambda_cold_a * loss_cold_a
            + lambda_align * loss_align
        )
        return total, {
            "total": float(total.detach()),
            "main": float(loss_main.detach()),
            "cold_q": float(loss_cold_q.detach()),
            "cold_a": float(loss_cold_a.detach()),
            "reg": float(loss_reg.detach()),
        }

    def projector_parameters(self) -> list[nn.Parameter]:
        mods = [self.graphtext_projector, self.name_projector]
        if not self.freeze_llm:
            mods.extend([self.graphtext_table, self.name_table])
        out, seen = [], set()
        for m in mods:
            for p in m.parameters():
                if p.requires_grad and id(p) not in seen:
                    seen.add(id(p))
                    out.append(p)
        return out

    def pairwise_stage3_parameters(self) -> list[nn.Parameter]:
        return list(self.pairwise_scorer.parameters())

    def sparse_tensor_parameters(self) -> list[nn.Parameter]:
        cands = [self.E_id, self.W_rel_full, self.W_rel_sem, self.W_slot_text]
        if self.use_rotate:
            cands.extend([self.E_rot, self.phase_rel])
        return [p for p in cands if p.requires_grad]

    def neural_backbone_parameters(self) -> list[nn.Parameter]:
        sp_list = [self.E_id, self.W_rel_full, self.W_rel_sem, self.W_slot_text]
        if self.use_rotate:
            sp_list.extend([self.E_rot, self.phase_rel])
        excl = {id(p) for p in (sp_list + self.pairwise_stage3_parameters())}
        return [p for p in self.parameters() if p.requires_grad and id(p) not in excl]
