"""Task 2 - FuseLinker+ model (384d hidden space, Funnel Projectors, 3-Stage Hierarchical Training).

Two inputs per node, produced by the same text encoder (N x 768, L2-normalised):
  graphtext : embedding of the verbalised train neighbourhood (-> g_v)
  name      : embedding of the intrinsic entity profile        (-> t_v)

Architecture:
  1. Funnel Projectors (768 -> 512 -> 384) for both t_v and g_v (no Decoder / no L_rec).
  2. Symmetric InfoNCE (L_CL, tau = 0.1) on L2-normalised projected views (g_unit, t_unit).
  3. Dynamic Gated Fusion: gamma_v = sigmoid(W_gamma [g_v; t_v] + b_gamma), zero-init -> gamma = 0.5.
  4. Hybrid Graph Branches:
     - Global PPR (APPNP K=10, alpha=0.15) on train graph with batch masked pairs removed, gathered to uniq_v.
     - Subgraph R-GCN (RelGraphConv, regularizer='bdd') on g_sub (keep_ids only).
     - Branch Fusion (MLP 768->384->384 or Gate) + residual z_sub.
  5. 3-Stage Hierarchical Training:
     - Stage 1A: Only Funnel Projectors with L_CL.
     - Stage 1B: Projectors + Gated Fusion + PPR + R-GCN + Mask Head with L_mask (no L_deg, no DistMult).
     - Stage 2 : Pre-trained Backbone + DistMult Head with L_DM (auxiliary heads removed).
     - Joint   : Simultaneous L_CL + L_mask + L_DM in one loop (for alt-joint ablation).
"""
from __future__ import annotations

import math
from contextlib import contextmanager

import torch
import torch.nn as nn
import torch.nn.functional as F
from dgl.nn.pytorch import RelGraphConv
from dgl.nn.pytorch.linear import TypedLinear

# Chunked TypedLinear forward for BDD regularizer to prevent CUDA OOM on large graphs (>40k edges)
_orig_typed_linear_forward = TypedLinear.forward


def _chunked_typed_linear_forward(self, x, x_type, sorted_by_type=False):
    if self.regularizer == "bdd" and x.shape[0] > 8000:
        w = self.get_weight().view(-1, self.num_bases, self.submat_in, self.submat_out)
        out = torch.empty((x.shape[0], self.out_size), dtype=x.dtype, device=x.device)
        for r in torch.unique(x_type):
            mask = x_type == r
            x_r = x[mask].view(-1, self.num_bases, self.submat_in)
            out[mask] = torch.einsum("ebi,bio->ebo", x_r, w[int(r.item())]).reshape(
                -1, self.out_size
            )
        return out
    return _orig_typed_linear_forward(self, x, x_type, sorted_by_type=sorted_by_type)


TypedLinear.forward = _chunked_typed_linear_forward


class CompactRelationGraph:
    """Fast per-relation sparse message passing with Relation-Balanced Normalization.

    Uses the exact weights of `RGCNBranch.layers` (`linear_r`, `loop_weight`, `bias`, `dropout`),
    while normalizing each relation type r at destination node v via:
      norm_blend(e) = alpha * 1 / (k(v) * d_r(v)) + (1 - alpha) * 1 / d(v)
    so rare relation types are not drowned out by high-frequency relations on heterogeneous graphs.
    """

    def __init__(self, num_nodes, num_rels, train_data, device, rel_balance_alpha=0.5):
        import numpy as np

        self.num_nodes = int(num_nodes)
        num_rels = int(num_rels)
        self.total_rels = num_rels * 2
        self.device = torch.device(device)

        src_orig = train_data[:, 0].astype("int64")
        rel_orig = train_data[:, 1].astype("int64")
        dst_orig = train_data[:, 2].astype("int64")

        src_np = np.concatenate([src_orig, dst_orig])
        dst_np = np.concatenate([dst_orig, src_orig])
        rel_np = np.concatenate([rel_orig, rel_orig + num_rels])

        deg_total = np.bincount(dst_np, minlength=self.num_nodes).astype("float32")
        edge_norm_total = 1.0 / np.maximum(deg_total[dst_np], 1.0)

        pair_key = dst_np * self.total_rels + rel_np
        uniq_keys, inv, counts = np.unique(pair_key, return_inverse=True, return_counts=True)
        deg_r = counts[inv].astype("float32")
        uniq_dst = uniq_keys // self.total_rels
        num_active_rels = np.bincount(uniq_dst, minlength=self.num_nodes).astype("float32")
        k_dst = np.maximum(num_active_rels[dst_np], 1.0)
        norm_rel = 1.0 / (k_dst * deg_r)

        norm_blend = (
            rel_balance_alpha * norm_rel + (1.0 - rel_balance_alpha) * edge_norm_total
        ).astype("float32")

        self.rel_specs = []
        for r in range(self.total_rels):
            mask = rel_np == r
            if not mask.any():
                self.rel_specs.append(None)
                continue
            s_r = src_np[mask]
            d_r = dst_np[mask]
            w_r = norm_blend[mask]
            u_dst, d_compact = np.unique(d_r, return_inverse=True)
            idx = torch.from_numpy(np.stack([d_compact, s_r], axis=0)).long().to(self.device)
            val = torch.from_numpy(w_r).float().to(self.device)
            sp = torch.sparse_coo_tensor(idx, val, (len(u_dst), self.num_nodes)).coalesce()
            self.rel_specs.append((torch.from_numpy(u_dst).long().to(self.device), sp))

    def forward_rgcn(self, rgcn_module, h, drop_edge=0.0):
        for layer in rgcn_module.layers:
            if layer.self_loop:
                loop_message = torch.matmul(layer.dropout(h), layer.loop_weight)
            lin = layer.linear_r
            w = lin.get_weight().view(self.total_rels, lin.num_bases, lin.submat_in, lin.submat_out)
            out = torch.zeros((self.num_nodes, lin.out_size), dtype=h.dtype, device=h.device)
            for r, spec in enumerate(self.rel_specs):
                if spec is None:
                    continue
                u_dst, sp = spec
                agg_r = torch.sparse.mm(sp, h)
                if drop_edge > 0.0 and rgcn_module.training:
                    agg_r = F.dropout(agg_r, p=drop_edge, training=True)
                x_r = agg_r.view(-1, lin.num_bases, lin.submat_in)
                trans_r = torch.einsum("nbi,bio->nbo", x_r, w[r]).reshape(-1, lin.out_size)
                out.index_add_(0, u_dst, trans_r)
            if layer.self_loop:
                out = out + loop_message
            if layer.bias is not None:
                out = out + layer.bias
            if layer.activation is not None:
                out = layer.activation(out)
            h = out
        return h


def normalize_input(x, mode="minmax"):
    """Global min-max per file, like the original EmbeddingLayer ('zscore' = per-dim option)."""
    x = torch.as_tensor(x, dtype=torch.float32)
    if mode == "minmax":
        return (x - x.min()) / (x.max() - x.min() + 1e-12)
    if mode == "zscore":
        return (x - x.mean(0, keepdim=True)) / (x.std(0, keepdim=True) + 1e-6)
    if mode == "none":
        return x.clone()
    raise ValueError(f"unknown input_norm {mode!r}")


@contextmanager
def batchnorm_eval(module):
    """Temporarily put every BatchNorm1d of `module` in eval mode (trap 7)."""
    state = [(m, m.training) for m in module.modules() if isinstance(m, nn.BatchNorm1d)]
    for m, _ in state:
        m.eval()
    try:
        yield
    finally:
        for m, was in state:
            m.train(was)


class FunnelProjector(nn.Module):
    """MLP Funnel 768 -> 512 -> 384 for both Text (t_v) and Graph-Text (g_v)."""

    def __init__(self, input_dim=768, inter_dim=512, hidden_dim=384, dropout=0.2):
        super().__init__()
        self.input_dim = int(input_dim)
        self.inter_dim = int(inter_dim)
        self.hidden_dim = int(hidden_dim)
        self.net = nn.Sequential(
            nn.Linear(self.input_dim, self.inter_dim),
            nn.BatchNorm1d(self.inter_dim),
            nn.ReLU(True),
            nn.Dropout(dropout),
            nn.Linear(self.inter_dim, self.hidden_dim),
        )

    def forward(self, x):
        return self.net(x)


# Alias kept for backwards compatibility if imported by name
GraphTextProjector = FunnelProjector


def info_nce(graphtext_unit, name_unit, temperature=0.1):
    """Symmetric InfoNCE: positive = same node, negatives = other nodes of the batch."""
    logits = graphtext_unit @ name_unit.t() / temperature
    target = torch.arange(logits.shape[0], device=logits.device)
    return 0.5 * (F.cross_entropy(logits, target) + F.cross_entropy(logits.t(), target))


class GatedFusion(nn.Module):
    """gamma = sigmoid(W [g; t] + b), z = gamma * g~ + (1 - gamma) * t~ ; W, b zero-init -> gamma = 0.5."""

    def __init__(self, hidden_dim):
        super().__init__()
        self.lin = nn.Linear(2 * hidden_dim, hidden_dim)
        nn.init.zeros_(self.lin.weight)
        nn.init.zeros_(self.lin.bias)

    def forward(self, g, t, g_unit, t_unit):
        gamma = torch.sigmoid(self.lin(torch.cat([g, t], dim=-1)))
        return gamma * g_unit + (1.0 - gamma) * t_unit, gamma


def appnp_propagate(adj, x, alpha=0.15, k=10):
    """Z^0 = x ; Z^{k+1} = (1 - alpha) Â Z^k + alpha x."""
    z = x
    for _ in range(k):
        z = (1.0 - alpha) * torch.sparse.mm(adj, z) + alpha * x
    return z


def mlp(in_dim, hidden_dim, out_dim, dropout=0.0):
    return nn.Sequential(
        nn.Linear(in_dim, hidden_dim),
        nn.ReLU(True),
        nn.Dropout(dropout),
        nn.Linear(hidden_dim, out_dim),
    )


def resolve_bdd_bases(hidden_dim: int, num_bases: int | None):
    """DGL RelGraphConv with regularizer='bdd' requires hidden_dim % num_bases == 0.
    For hidden_dim=384, 24 (block size 16) or 16 (block size 24) are the closest divisors to 20.
    """
    if num_bases is None or num_bases < 0:
        return None
    hidden_dim = int(hidden_dim)
    num_bases = int(num_bases)
    if hidden_dim % num_bases == 0:
        return num_bases
    divisors = [d for d in range(1, hidden_dim + 1) if hidden_dim % d == 0]
    # Prefer the closest divisor; break ties toward larger num_bases (smaller block size, closer to 20->24)
    return min(divisors, key=lambda d: (abs(d - num_bases), -d))


class RGCNBranch(nn.Module):
    """The original RGCN hidden layers (RelGraphConv, 'bdd'), without its EmbeddingLayer."""

    def __init__(
        self, hidden_dim, num_relations, num_bases, num_hidden_layers, dropout, use_self_loop=True
    ):
        super().__init__()
        resolved_bases = resolve_bdd_bases(hidden_dim, num_bases)
        self.num_bases = resolved_bases
        self.layers = nn.ModuleList()
        for idx in range(num_hidden_layers):
            act = F.relu if idx < num_hidden_layers - 1 else None
            self.layers.append(
                RelGraphConv(
                    in_feat=hidden_dim,
                    out_feat=hidden_dim,
                    num_rels=num_relations,
                    regularizer="bdd",
                    num_bases=resolved_bases,
                    activation=act,
                    self_loop=use_self_loop,
                    dropout=dropout,
                )
            )

    def forward(self, graph, h, rel_ids, norm):
        for layer in self.layers:
            h = layer(graph, h, rel_ids, norm)
        return h


class FuseLinkerPlus(nn.Module):
    def __init__(self, num_nodes, num_rels, graphtext_embeddings, name_embeddings, args):
        super().__init__()
        d = int(getattr(args, "n_hidden", 384))
        d_inter = int(getattr(args, "projector_hidden", 512))
        self.num_nodes = int(num_nodes)
        self.num_rels = int(num_rels)
        self.hidden_dim = d
        self.projector_hidden = d_inter
        self.args = args

        self.input_fusion = getattr(args, "input_fusion", "gate")        # 'fixed' | 'gate'
        self.use_ppr = bool(getattr(args, "use_ppr", 1))
        self.branch_mode = getattr(args, "branch_mode", "parallel")      # 'parallel' | 'serial'
        self.branch_fusion = getattr(args, "branch_fusion", "mlp")       # 'mlp' | 'gate'
        self.mask_head_type = getattr(args, "mask_head", "relation")     # 'relation' | 'link'
        self.input_norm_mode = getattr(args, "input_norm", "minmax")
        self.freeze_tables = bool(getattr(args, "freeze", False))
        if self.branch_mode in ("serial", "ppr_only") and not self.use_ppr:
            raise ValueError(f"--branch_mode {self.branch_mode} needs --use_ppr 1")

        # 1. Input tables (global normalisation per file, like EmbeddingLayer)
        gt = normalize_input(graphtext_embeddings, self.input_norm_mode)
        nm = normalize_input(name_embeddings, self.input_norm_mode)
        self.graphtext_table = nn.Embedding.from_pretrained(gt, freeze=self.freeze_tables)
        self.name_table = nn.Embedding.from_pretrained(nm, freeze=self.freeze_tables)

        # 2. Funnel Projectors (768 -> 512 -> 384) for both views (no Decoder, no L_rec)
        dropout_in = float(getattr(args, "dropout_input", 0.2))
        self.graphtext_projector = FunnelProjector(gt.shape[1], d_inter, d, dropout_in)
        self.name_projector = FunnelProjector(nm.shape[1], d_inter, d, dropout_in)

        # 3. Dynamic Gated Fusion
        if self.input_fusion == "gate":
            self.gated_fusion = GatedFusion(d)
        self.fusion_scale = math.sqrt(d) if getattr(args, "fusion_scale", True) else 1.0

        # 4. Hybrid Graph Branches (PPR + R-GCN) & Branch Fusion
        dropout_rgcn = float(getattr(args, "dropout", 0.2))
        self.rgcn = RGCNBranch(
            d,
            num_rels * 2,
            int(getattr(args, "num_bases", 20)),
            int(getattr(args, "num_hidden_layers", 1)),
            dropout_rgcn,
            use_self_loop=bool(getattr(args, "use_self_loop", 1)),
        )
        if self.use_ppr:
            if self.branch_mode == "serial":
                self.serial_mlp = mlp(2 * d, d, d)
            elif self.branch_mode == "ppr_only":
                pass
            elif self.branch_fusion == "mlp":
                self.branch_mlp = mlp(2 * d, d, d)
            else:
                self.branch_gate = nn.Linear(2 * d, d)

        # 5. Heads: Head 1 DistMult (Stage 2) and Head Masked Relation (Stage 1B)
        self.relation_weights = nn.Parameter(torch.Tensor(num_rels, d))
        nn.init.xavier_uniform_(self.relation_weights, gain=nn.init.calculate_gain("relu"))
        n_mask_out = num_rels + 1 if self.mask_head_type == "relation" else 1
        self.mask_head = mlp(3 * d, d, n_mask_out, dropout=dropout_rgcn)

        # 6. Full-Graph 1-vs-All + Degree-Confident Structural Residual + Cold-Start Inductive Branch
        self.full_1vsall = bool(getattr(args, "full_1vsall", 0))
        if self.full_1vsall:
            self.struct_emb = nn.Embedding(self.num_nodes, d)
            nn.init.zeros_(self.struct_emb.weight)
            self.out_norm = nn.LayerNorm(d)
            self.register_buffer("has_deg", torch.ones(self.num_nodes, 1))
            self.register_buffer("deg_conf", torch.ones(self.num_nodes, 1))

    @torch.no_grad()
    def set_train_degrees(self, train_degree):
        """Populate degree masks (`has_deg` and smooth `deg_conf`) from training degrees."""
        if not self.full_1vsall:
             return
        deg = torch.as_tensor(
            train_degree, dtype=torch.float32, device=self.has_deg.device
        ).view(-1, 1)
        self.has_deg.copy_((deg > 0).float())
        tau = float(getattr(self.args, "deg_conf_tau", 0.0))
        if tau > 0:
            self.deg_conf.copy_(deg / (deg + tau))
        else:
            self.deg_conf.copy_((deg > 0).float())

    # ------------------------------------------------------------------ table switching (OOF)
    @torch.no_grad()
    def set_graphtext_embeddings(self, raw_graphtext_embeddings):
        """Update graphtext_table weights in-place (used for Out-of-Fold dynamic fold switching)."""
        cache = getattr(self, "_gt_norm_cache", None)
        if cache is None:
            cache = {}
            self._gt_norm_cache = cache
        dev = self.graphtext_table.weight.device
        key = (id(raw_graphtext_embeddings), dev)
        if key not in cache:
            cache[key] = normalize_input(raw_graphtext_embeddings, self.input_norm_mode).to(dev)
        self.graphtext_table.weight.data.copy_(cache[key])

    # ------------------------------------------------------------------ encode
    def encode_projectors(self, node_ids):
        """Stage 1A forward: only Funnel Projectors + L2 normalisation (no GNN, no GatedFusion)."""
        gt_in = self.graphtext_table(node_ids)
        nm_in = self.name_table(node_ids)
        g = self.graphtext_projector(gt_in)
        t = self.name_projector(nm_in)
        g_unit = F.normalize(g, dim=-1)
        t_unit = F.normalize(t, dim=-1)
        return {"g": g, "t": t, "g_unit": g_unit, "t_unit": t_unit}

    def encode_nodes(self, node_ids):
        """Steps 1-3 for global `node_ids` -> dict with g, t, g_unit, t_unit, gamma, z."""
        proj = self.encode_projectors(node_ids)
        g, t, g_unit, t_unit = proj["g"], proj["t"], proj["g_unit"], proj["t_unit"]
        if self.input_fusion == "gate":
            z, gamma = self.gated_fusion(g, t, g_unit, t_unit)
        else:
            gamma_value = 1.0 - float(getattr(self.args, "w", 0.5))
            gamma = torch.full_like(g_unit, gamma_value)
            z = gamma_value * g_unit + (1.0 - gamma_value) * t_unit
        z = z * self.fusion_scale
        return {"g": g, "t": t, "g_unit": g_unit, "t_unit": t_unit, "gamma": gamma, "z": z}

    def _encode_all_with_batch(self, uniq_v_t, enc_sub):
        """z for all N nodes: subgraph rows from the train-mode pass, the rest with BN in eval."""
        all_ids = torch.arange(self.num_nodes, device=uniq_v_t.device)
        with batchnorm_eval(self):
            z_all = self.encode_nodes(all_ids)["z"]
        z_all = z_all.index_copy(0, uniq_v_t, enc_sub["z"])
        return z_all

    # ------------------------------------------------------------------ graph backbone
    def _combine(self, z_nodes, h_ppr, graph, rel_ids, norm, return_beta=False):
        use_res = bool(getattr(self.args, "residual", 1))
        beta = None
        if not self.use_ppr:
            if int(getattr(self.args, "num_hidden_layers", 1)) == 0:
                out = z_nodes
            else:
                h = self.rgcn(graph, z_nodes, rel_ids, norm)
                out = h + z_nodes if use_res else h
            return (out, beta) if return_beta else out
        if self.branch_mode == "ppr_only":
            out = h_ppr + z_nodes if use_res else h_ppr
            return (out, beta) if return_beta else out
        if self.branch_mode == "serial":
            x = self.serial_mlp(torch.cat([z_nodes, h_ppr], dim=-1))
            h = self.rgcn(graph, x, rel_ids, norm)
            out = h + z_nodes if use_res else h
            return (out, beta) if return_beta else out
        h_rgcn = self.rgcn(graph, z_nodes, rel_ids, norm)
        pair = torch.cat([h_ppr, h_rgcn], dim=-1)
        if self.branch_fusion == "mlp":
            h = self.branch_mlp(pair)
        else:
            beta = torch.sigmoid(self.branch_gate(pair))
            h = beta * h_ppr + (1.0 - beta) * h_rgcn
        out = h + z_nodes if use_res else h
        return (out, beta) if return_beta else out

    def forward_train(self, g_sub, uniq_v, rel_ids, norm, ppr_adj=None):
        """Backbone forward on a sampled subgraph -> h [|uniq_v|, 384], enc dict.

        Encoding all N nodes in one unified pass ensures all nodes share identical
        BatchNorm1d statistics (no split between uniq_v and ~uniq_v in PPR diffusion,
        and no degree-biased running stats drift between train and eval).
        """
        all_ids = torch.arange(self.num_nodes, device=uniq_v.device)
        enc_all = self.encode_nodes(all_ids)
        enc = {k: v[uniq_v] for k, v in enc_all.items()}
        h_ppr = None
        if self.use_ppr:
            if ppr_adj is None:
                raise ValueError("use_ppr needs ppr_adj in training")
            alpha = float(getattr(self.args, "ppr_alpha", 0.15))
            k = int(getattr(self.args, "ppr_k", 10))
            h_ppr = appnp_propagate(ppr_adj, enc_all["z"], alpha, k)[uniq_v]
        h = self._combine(enc["z"], h_ppr, g_sub, rel_ids, norm)
        return h, enc

    def forward_full_1vsall(self, compact_graph, ppr_adj=None, drop_edge=0.0):
        """Full-graph forward returning (h_all, h_cold, enc) for 1-vs-All + Bilateral Cold-Start training."""
        device = self.relation_weights.device
        all_ids = torch.arange(self.num_nodes, device=device)
        proj = self.encode_projectors(all_ids)
        g, t, g_unit, t_unit = proj["g"], proj["t"], proj["g_unit"], proj["t_unit"]
        if self.input_fusion == "gate":
            _, gamma = self.gated_fusion(g, t, g_unit, t_unit)
        else:
            gamma_value = 1.0 - float(getattr(self.args, "w", 0.5))
            gamma = torch.full_like(g_unit, gamma_value)
        # Degree-0 nodes have empty boilerplate graph-text -> force gamma_eff = 0 on degree-0 nodes
        use_deg_gate = bool(getattr(self.args, "use_deg_gate", 1))
        gamma_eff = gamma * self.has_deg if use_deg_gate else gamma
        use_struct_emb = bool(getattr(self.args, "use_struct_emb", 1))
        if use_struct_emb:
            s_res = F.dropout(self.struct_emb.weight, p=0.2, training=self.training) * self.deg_conf
        else:
            s_res = 0.0
        z = (gamma_eff * g_unit + (1.0 - gamma_eff) * t_unit) * self.fusion_scale + s_res
        z_cold = t_unit * self.fusion_scale

        alpha = float(getattr(self.args, "ppr_alpha", 0.15))
        k = int(getattr(self.args, "ppr_k", 10))
        use_res = bool(getattr(self.args, "residual", 1))
        beta = None

        if not self.use_ppr:
            if int(getattr(self.args, "num_hidden_layers", 1)) == 0:
                h_comb = z
            else:
                h_comb = compact_graph.forward_rgcn(self.rgcn, z, drop_edge=drop_edge)
        elif self.branch_mode == "ppr_only":
            h_comb = appnp_propagate(ppr_adj, z, alpha, k)
        elif self.branch_mode == "serial":
            h_ppr = appnp_propagate(ppr_adj, z, alpha, k)
            x = self.serial_mlp(torch.cat([z, h_ppr], dim=-1))
            h_comb = compact_graph.forward_rgcn(self.rgcn, x, drop_edge=drop_edge)
        else:
            h_ppr = appnp_propagate(ppr_adj, z, alpha, k)
            h_rgcn = compact_graph.forward_rgcn(self.rgcn, z, drop_edge=drop_edge)
            pair = torch.cat([h_ppr, h_rgcn], dim=-1)
            if self.branch_fusion == "mlp":
                h_comb = self.branch_mlp(pair)
            else:
                beta = torch.sigmoid(self.branch_gate(pair))
                h_comb = beta * h_ppr + (1.0 - beta) * h_rgcn
        h = self.out_norm(h_comb + z if use_res else h_comb)

        # Cold-start degree-0 inductive path (self-loop only in PPR and R-GCN)
        h_ppr_cold = z_cold
        h_rgcn_cold = z_cold
        for layer in self.rgcn.layers:
            h_rgcn_cold = torch.matmul(layer.dropout(h_rgcn_cold), layer.loop_weight)
            if layer.bias is not None:
                h_rgcn_cold = h_rgcn_cold + layer.bias
            if layer.activation is not None:
                h_rgcn_cold = layer.activation(h_rgcn_cold)
        if not self.use_ppr:
            if int(getattr(self.args, "num_hidden_layers", 1)) == 0:
                h_comb_cold = z_cold
            else:
                h_comb_cold = h_rgcn_cold
        elif self.branch_mode == "ppr_only":
            h_comb_cold = h_ppr_cold
        elif self.branch_mode == "serial":
            x_cold = self.serial_mlp(torch.cat([z_cold, h_ppr_cold], dim=-1))
            h_comb_cold = x_cold
            for layer in self.rgcn.layers:
                h_comb_cold = torch.matmul(layer.dropout(h_comb_cold), layer.loop_weight)
                if layer.bias is not None:
                    h_comb_cold = h_comb_cold + layer.bias
                if layer.activation is not None:
                    h_comb_cold = layer.activation(h_comb_cold)
        else:
            pair_cold = torch.cat([h_ppr_cold, h_rgcn_cold], dim=-1)
            if self.branch_fusion == "mlp":
                h_comb_cold = self.branch_mlp(pair_cold)
            else:
                beta_cold = torch.sigmoid(self.branch_gate(pair_cold))
                h_comb_cold = beta_cold * h_ppr_cold + (1.0 - beta_cold) * h_rgcn_cold
        h_cold = self.out_norm(h_comb_cold + z_cold if use_res else h_comb_cold)

        enc = {"g": g, "t": t, "g_unit": g_unit, "t_unit": t_unit, "gamma": gamma_eff, "z": z}
        if beta is not None:
            enc["beta"] = beta
        return h, h_cold, enc

    def loss_full_1vsall(self, h_all, h_cold, batch_triples, chunk_size=2048):
        """1-vs-All Softmax Cross-Entropy + Bilateral Cold-Start Inductive Loss."""
        s, r, o = batch_triples[:, 0], batch_triples[:, 1], batch_triples[:, 2]
        w_r = self.relation_weights[r]
        ls = float(getattr(self.args, "label_smoothing", 0.05))
        lam_cold = float(getattr(self.args, "lambda_cold", 0.35))
        lam_align = float(getattr(self.args, "lambda_align_cold", 0.5))

        # Bilateral Cold-Start Inductive mask (simulates c2_one_seen & c3_both_unseen)
        if lam_cold > 0.0:
            cold_mask = (torch.rand((self.num_nodes, 1), device=h_all.device) < 0.20) | (
                self.has_deg == 0
            )
            h_mix = torch.where(cold_mask, h_cold, h_all)
        else:
            h_mix = None

        B = len(s)
        if B <= chunk_size:
            loss_tail = F.cross_entropy((h_all[s] * w_r) @ h_all.t(), o, label_smoothing=ls)
            loss_head = F.cross_entropy((h_all[o] * w_r) @ h_all.t(), s, label_smoothing=ls)
            loss_main = 0.5 * (loss_tail + loss_head)

            if lam_cold > 0.0:
                loss_tail_cold = F.cross_entropy((h_cold[s] * w_r) @ h_mix.t(), o, label_smoothing=ls)
                loss_head_cold = F.cross_entropy((h_cold[o] * w_r) @ h_mix.t(), s, label_smoothing=ls)
                loss_cold = 0.5 * (loss_tail_cold + loss_head_cold)
            else:
                loss_cold = torch.zeros_like(loss_main)
        else:
            main_parts, cold_parts = [], []
            for start in range(0, B, chunk_size):
                end = min(start + chunk_size, B)
                sc, rc, oc = s[start:end], w_r[start:end], o[start:end]
                w_c = (end - start) / B
                lt = F.cross_entropy((h_all[sc] * rc) @ h_all.t(), oc, label_smoothing=ls)
                lh = F.cross_entropy((h_all[oc] * rc) @ h_all.t(), sc, label_smoothing=ls)
                main_parts.append(0.5 * (lt + lh) * w_c)
                if lam_cold > 0.0:
                    ltc = F.cross_entropy((h_cold[sc] * rc) @ h_mix.t(), oc, label_smoothing=ls)
                    lhc = F.cross_entropy((h_cold[oc] * rc) @ h_mix.t(), sc, label_smoothing=ls)
                    cold_parts.append(0.5 * (ltc + lhc) * w_c)
            loss_main = sum(main_parts)
            loss_cold = sum(cold_parts) if lam_cold > 0.0 else torch.zeros_like(loss_main)

        if lam_align > 0.0:
            uniq_b = torch.unique(torch.cat([s, o]))
            loss_align = F.mse_loss(h_cold[uniq_b], h_all[uniq_b].detach())
        else:
            loss_align = torch.zeros_like(loss_main)

        total = loss_main + lam_cold * loss_cold + lam_align * loss_align
        return total, {"total": total.detach(), "dm": loss_main.detach(), "dm_pred": loss_cold.detach()}

    def forward_eval(self, train_graph, rel_ids, norm, ppr_adj=None, compact_graph=None):
        """Full train graph, all N nodes -> h [N, 384], enc dict."""
        if self.full_1vsall and compact_graph is not None:
            h, _, enc = self.forward_full_1vsall(compact_graph, ppr_adj=ppr_adj, drop_edge=0.0)
            return h, enc
        device = self.relation_weights.device
        all_ids = torch.arange(self.num_nodes, device=device)
        enc = self.encode_nodes(all_ids)
        h_ppr = None
        if self.use_ppr:
            alpha = float(getattr(self.args, "ppr_alpha", 0.15))
            k = int(getattr(self.args, "ppr_k", 10))
            h_ppr = appnp_propagate(ppr_adj, enc["z"], alpha, k)
        h, beta = self._combine(enc["z"], h_ppr, train_graph, rel_ids, norm, return_beta=True)
        if beta is not None:
            enc["beta"] = beta
        return h, enc

    # ------------------------------------------------------------------ heads & losses
    def calculate_score(self, embeddings, triplets):
        return torch.sum(
            embeddings[triplets[:, 0]]
            * self.relation_weights[triplets[:, 1]]
            * embeddings[triplets[:, 2]],
            dim=1,
        )

    def distmult_loss(self, embeddings, triplets, labels):
        score = self.calculate_score(embeddings, triplets)
        pred = F.binary_cross_entropy_with_logits(score, labels)
        reg = torch.mean(embeddings.pow(2)) + torch.mean(self.relation_weights.pow(2))
        reg_param = float(getattr(self.args, "reg_param", 0.01))
        return pred + reg_param * reg, pred

    def mask_logits(self, h, pairs):
        if self.mask_head is None:
            raise RuntimeError("mask_head has been detached for Stage 2.")
        hh, ht = h[pairs[:, 0]], h[pairs[:, 1]]
        return self.mask_head(torch.cat([hh, ht, hh * ht], dim=-1))

    def mask_loss(self, h, mask_pairs, mask_labels):
        logits = self.mask_logits(h, mask_pairs)
        if self.mask_head_type == "relation":
            return F.cross_entropy(logits, mask_labels)
        target = (mask_labels < self.num_rels).float()
        return F.binary_cross_entropy_with_logits(logits.squeeze(-1), target)

    def cl_loss(self, enc):
        temp = float(getattr(self.args, "cl_temperature", 0.1))
        return info_nce(enc["g_unit"], enc["t_unit"], temp)

    # ------------------------------------------------------------------ 3-Stage entrypoints
    def forward_stage1a(self, node_ids):
        """Stage 1A: View Alignment Pre-training. ONLY Funnel Projectors + L_CL."""
        enc = self.encode_projectors(node_ids)
        loss_cl = self.cl_loss(enc)
        return loss_cl, {"total": loss_cl, "cl": loss_cl}, enc

    def forward_stage1b(self, g_sub, uniq_v, rel_ids, norm, ppr_adj, mask_pairs, mask_labels):
        """Stage 1B: Masked Graph Modeling Pre-training. Backbone + Mask Head, ONLY L_mask."""
        h, enc = self.forward_train(g_sub, uniq_v, rel_ids, norm, ppr_adj)
        loss_mask = self.mask_loss(h, mask_pairs, mask_labels)
        return loss_mask, {"total": loss_mask, "mask": loss_mask}, h, enc

    def forward_stage2(self, g_sub, uniq_v, rel_ids, norm, ppr_adj, dm_samples, dm_labels):
        """Stage 2: Target Task Fine-tuning. Pre-trained Backbone + DistMult Head, ONLY L_DM."""
        h, enc = self.forward_train(g_sub, uniq_v, rel_ids, norm, ppr_adj)
        loss_dm, pred_dm = self.distmult_loss(h, dm_samples, dm_labels)
        return loss_dm, {"total": loss_dm, "dm": loss_dm, "dm_pred": pred_dm}, h, enc

    def get_loss(self, h, enc, batch, stage="stage2"):
        """Compute loss according to `stage` ('stage1a' | 'stage1b' | 'stage2' | 'joint')."""
        if stage == "stage1a":
            loss_cl = self.cl_loss(enc)
            return loss_cl, {"total": loss_cl, "cl": loss_cl}
        if stage == "stage1b":
            loss_mask = self.mask_loss(h, batch["mask_pairs"], batch["mask_labels"])
            return loss_mask, {"total": loss_mask, "mask": loss_mask}
        if stage == "stage2":
            loss_dm, pred_dm = self.distmult_loss(h, batch["dm_samples"], batch["dm_labels"])
            return loss_dm, {"total": loss_dm, "dm": loss_dm, "dm_pred": pred_dm}
        if stage == "joint":
            losses = {}
            loss_dm, losses["dm_pred"] = self.distmult_loss(
                h, batch["dm_samples"], batch["dm_labels"]
            )
            losses["dm"] = loss_dm
            loss_mask = self.mask_loss(h, batch["mask_pairs"], batch["mask_labels"])
            losses["mask"] = loss_mask
            loss_cl = self.cl_loss(enc)
            losses["cl"] = loss_cl
            w_cl = float(getattr(self.args, "lambda_cl", 1.0))
            w_mask = float(getattr(self.args, "lambda_mask", 1.0))
            total = loss_dm + w_mask * loss_mask + w_cl * loss_cl
            losses["total"] = total
            return total, losses
        raise ValueError(f"Unknown stage {stage!r}")

    def remove_auxiliary_heads(self):
        """Detach auxiliary mask_head for Stage 2 so 100% of parameters belong to Backbone + DistMult."""
        self.mask_head = None

    # ------------------------------------------------------------------ parameter groups & checkpoints
    def projector_modules(self):
        mods = [self.graphtext_projector, self.name_projector]
        if not self.freeze_tables:
            mods.extend([self.graphtext_table, self.name_table])
        return mods

    def projector_parameters(self):
        seen = set()
        params = []
        for m in self.projector_modules():
            for p in m.parameters():
                if p.requires_grad and id(p) not in seen:
                    seen.add(id(p))
                    params.append(p)
        return params

    def non_projector_parameters(self):
        proj_ids = {id(p) for p in self.projector_parameters()}
        return [p for p in self.parameters() if p.requires_grad and id(p) not in proj_ids]

    def build_optimizer(self, stage, lr=1e-3, lr_proj_stage1b=1e-4, lr_proj_stage2=3e-4):
        """Construct stage-appropriate Adam optimizer with differential learning rates for Projectors."""
        if stage == "stage1a":
            return torch.optim.Adam(self.projector_parameters(), lr=lr)
        if stage == "stage1b":
            proj_params = self.projector_parameters()
            other_params = [
                p for p in self.non_projector_parameters() if p is not self.relation_weights
            ]
            groups = []
            if proj_params and lr_proj_stage1b > 0:
                groups.append({"params": proj_params, "lr": lr_proj_stage1b})
            elif proj_params and lr_proj_stage1b <= 0:
                for p in proj_params:
                    p.requires_grad_(False)
            groups.append({"params": other_params, "lr": lr})
            return torch.optim.Adam(groups, lr=lr)
        if stage == "stage2":
            self.remove_auxiliary_heads()
            proj_params = self.projector_parameters()
            for p in proj_params:
                p.requires_grad_(True)
            other_params = self.non_projector_parameters()
            groups = []
            if proj_params and lr_proj_stage2 > 0:
                groups.append({"params": proj_params, "lr": lr_proj_stage2})
            elif proj_params and lr_proj_stage2 <= 0:
                for p in proj_params:
                    p.requires_grad_(False)
            groups.append({"params": other_params, "lr": lr})
            return torch.optim.Adam(groups, lr=lr)
        if stage == "joint":
            return torch.optim.Adam(
                [p for p in self.parameters() if p.requires_grad], lr=lr
            )
        raise ValueError(f"Unknown stage {stage!r}")

    def load_stage1a_checkpoint(self, ckpt_or_path, map_location="cpu"):
        """Load Funnel Projectors (and unfrozen tables if applicable) from Stage 1A checkpoint."""
        ckpt = (
            torch.load(ckpt_or_path, map_location=map_location)
            if isinstance(ckpt_or_path, (str, bytes)) or hasattr(ckpt_or_path, "__fspath__")
            else ckpt_or_path
        )
        state = ckpt["state_dict"] if "state_dict" in ckpt else ckpt
        prefixes = ("graphtext_projector.", "name_projector.")
        if not self.freeze_tables:
            prefixes = prefixes + ("graphtext_table.", "name_table.")
        filtered = {k: v for k, v in state.items() if k.startswith(prefixes)}
        missing, unexpected = self.load_state_dict(filtered, strict=False)
        for prefix in ("graphtext_projector.", "name_projector."):
            if not any(k.startswith(prefix) for k in filtered):
                raise KeyError(f"Stage 1A checkpoint missing {prefix} weights")
        return filtered

    def load_stage1b_checkpoint(self, ckpt_or_path, map_location="cpu"):
        """Load full pre-trained Backbone (Projectors + GatedFusion + PPR/RGCN + BranchFusion) from Stage 1B."""
        ckpt = (
            torch.load(ckpt_or_path, map_location=map_location)
            if isinstance(ckpt_or_path, (str, bytes)) or hasattr(ckpt_or_path, "__fspath__")
            else ckpt_or_path
        )
        state = ckpt["state_dict"] if "state_dict" in ckpt else ckpt
        backbone_prefixes = (
            "graphtext_projector.",
            "name_projector.",
            "gated_fusion.",
            "rgcn.",
            "serial_mlp.",
            "branch_mlp.",
            "branch_gate.",
            "out_norm.",
            "struct_emb.",
        )
        if not self.freeze_tables:
            backbone_prefixes = backbone_prefixes + ("graphtext_table.", "name_table.")
        filtered = {k: v for k, v in state.items() if k.startswith(backbone_prefixes)}
        self.load_state_dict(filtered, strict=False)
        for prefix in ("graphtext_projector.", "name_projector.", "rgcn."):
            if not any(k.startswith(prefix) for k in filtered):
                raise KeyError(f"Stage 1B checkpoint missing {prefix} weights")
        return filtered
