"""Exact Leave-Target-Out Pairwise Multi-Hop Structural, Collaborative, Cross-Relation & Text-KNN Homolog Engine.

Strict Zero-Leakage Invariants:
1. Built strictly from `train_data` and intrinsic `name_embeddings` (0 valid/test edges ever read).
2. All 11 pairwise channels are pure non-negative topological / semantic-homolog evidence channels (`>= 0`):
     0: p_sym_2         (exact 2-hop symmetric-norm walk, leave-target-pair-out)
     1: p_sym_3         (exact 3-hop symmetric-norm walk, leave-target-pair-out)
     2: ppr_sym_ge2     (APPNP multi-hop sum k=2..K_sym, leave-target-pair-out)
     3: p_rw_2          (exact 2-hop random-walk, leave-target-pair-out)
     4: ppr_rw_ge2      (PPR-rw multi-hop sum k=2..K_rw, leave-target-pair-out)
     5: aa_2hop         (exact 2-hop Adamic-Adar, leave-target-pair-out)
     6: any_to_qr_2hop  (2-hop cross-relation bridge: u --[any \ (u,v)]--> x --[q_r]--> v)
     7: qr_to_any_2hop  (2-hop cross-relation bridge: u --[q_r \ (u,v)]--> x --[any \ (u,v)]--> v)
     8: rel_3hop_collab (3-hop relation collaborative filtering: u --[q_r]--> v' --[q_r^-1]--> u'(!=u) --[q_r]--> v)
     9: sim_q           (Query Text-KNN homolog edge copy: S_text[q] @ A_qr, zero-diagonal)
    10: sim_a           (Answer Text-KNN homolog edge copy: S_text[v] @ A_qr[q], zero-diagonal)
   (No asymmetric leave-one-out node-degree indicators are included, eliminating train/eval distribution shift.)
"""
from __future__ import annotations

import warnings

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

warnings.filterwarnings("ignore", message="Sparse CSR tensor support is in beta state")


class StructuralPairwiseEngine:
    """Precomputes fast low-VRAM GPU CSR operators from `train_data` + `name_embeddings`."""

    NUM_STATIC_CHANNELS = 11

    def __init__(
        self,
        num_nodes: int,
        num_rels: int,
        train_data: np.ndarray,
        name_embeddings: np.ndarray | torch.Tensor,
        device: torch.device | str,
        knn_k: int = 15,
        knn_temp: float = 0.07,
        ppr_alpha: float = 0.15,
        ppr_k_sym: int = 6,
        ppr_k_rw: int = 6,
        use_ptype: bool = True,
    ):
        self.use_ptype = bool(use_ptype)
        self.N = int(num_nodes)
        self.R = int(num_rels)
        self.R2 = self.R * 2
        self.device = torch.device(device)
        self.ppr_alpha = float(ppr_alpha)
        self.ppr_k_sym = int(ppr_k_sym)
        self.ppr_k_rw = int(ppr_k_rw)

        tr = np.asarray(train_data, dtype=np.int64)
        h_orig, r_orig, t_orig = tr[:, 0], tr[:, 1], tr[:, 2]

        # 1. Loopless binary undirected adjacency A
        off = h_orig != t_orig
        u_min = np.minimum(h_orig[off], t_orig[off])
        v_max = np.maximum(h_orig[off], t_orig[off])
        und_keys = np.unique(u_min * self.N + v_max)
        u_und = und_keys // self.N
        v_und = und_keys % self.N

        rows_und = np.concatenate([u_und, v_und])
        cols_und = np.concatenate([v_und, u_und])
        deg_und = np.bincount(rows_und, minlength=self.N).astype(np.float32)

        self.und_pair_keys = torch.from_numpy(und_keys).long().to(self.device)
        self.deg_und = torch.from_numpy(deg_und).float().to(self.device)
        deg_safe = np.maximum(deg_und, 1.0)
        self.deg_inv_sqrt = torch.from_numpy(deg_safe ** -0.5).float().to(self.device)
        self.deg_inv = torch.from_numpy(1.0 / deg_safe).float().to(self.device)

        idx_und = torch.from_numpy(np.stack([rows_und, cols_und], axis=0)).long().to(self.device)
        vals_sym = torch.from_numpy((deg_safe[rows_und] * deg_safe[cols_und]) ** -0.5).float().to(self.device)
        self.M_sym = torch.sparse_coo_tensor(idx_und, vals_sym, (self.N, self.N)).coalesce().to_sparse_csr()

        vals_rw_T = torch.from_numpy(1.0 / deg_safe[cols_und]).float().to(self.device)
        self.P_rw_T = torch.sparse_coo_tensor(idx_und, vals_rw_T, (self.N, self.N)).coalesce().to_sparse_csr()

        vals_bin = torch.ones(len(rows_und), dtype=torch.float32, device=self.device)
        self.A_bin = torch.sparse_coo_tensor(idx_und, vals_bin, (self.N, self.N)).coalesce().to_sparse_csr()
        aa_w = np.where(deg_und > 1.0, 1.0 / np.log(np.maximum(deg_und, 2.0)), 0.0).astype(np.float32)
        self.aa_weight = torch.from_numpy(aa_w).float().to(self.device)

        # 2. Per-relation directed loopless operators
        self.rel_T_norm = []
        self.rel_F_norm = []
        self.rel_T_bin = []

        all_src = np.concatenate([h_orig, t_orig])
        all_dst = np.concatenate([t_orig, h_orig])
        all_rel = np.concatenate([r_orig, r_orig + self.R])

        for rr in range(self.R2):
            m = (all_rel == rr) & (all_src != all_dst)
            if not m.any():
                empty_idx = torch.zeros((2, 0), dtype=torch.long, device=self.device)
                empty_val = torch.zeros((0,), dtype=torch.float32, device=self.device)
                sp_empty = torch.sparse_coo_tensor(empty_idx, empty_val, (self.N, self.N)).coalesce()
                self.rel_T_norm.append(sp_empty)
                self.rel_F_norm.append(sp_empty)
                self.rel_T_bin.append(sp_empty)
                continue
            sr = all_src[m]
            dr = all_dst[m]
            rkeys = np.unique(sr * self.N + dr)
            sr = rkeys // self.N
            dr = rkeys % self.N

            d_out = np.maximum(np.bincount(sr, minlength=self.N).astype(np.float32), 1.0)
            d_in = np.maximum(np.bincount(dr, minlength=self.N).astype(np.float32), 1.0)
            w_norm = ((d_out[sr] * d_in[dr]) ** -0.5).astype(np.float32)
            w_bin = (1.0 / d_out[sr]).astype(np.float32)

            idx_T = torch.from_numpy(np.stack([dr, sr], axis=0)).long().to(self.device)
            idx_F = torch.from_numpy(np.stack([sr, dr], axis=0)).long().to(self.device)
            vn_t = torch.from_numpy(w_norm).to(self.device)
            vb_t = torch.from_numpy(w_bin).to(self.device)

            self.rel_T_norm.append(
                torch.sparse_coo_tensor(idx_T, vn_t, (self.N, self.N)).coalesce().to_sparse_csr()
            )
            self.rel_F_norm.append(
                torch.sparse_coo_tensor(idx_F, vn_t, (self.N, self.N)).coalesce().to_sparse_csr()
            )
            self.rel_T_bin.append(
                torch.sparse_coo_tensor(idx_T, vb_t, (self.N, self.N)).coalesce().to_sparse_csr()
            )

        # 3. Zero-Diagonal Intrinsic Text-KNN Graph S_text [N, N]
        self.knn_k = min(int(knn_k), self.N - 1)
        self.knn_idx, self.knn_w, self.S_text, self.S_text_T = self._build_text_knn(
            name_embeddings, self.knn_k, float(knn_temp)
        )

        # 4. Zero-Leakage Entity-Type Slot Compatibility Gate P_type(q_r, v) in [0, 1]:
        #    Combines empirical slot occupancy with zero-diagonal Text-KNN homolog slot occupancy so
        #    wrong-type hubs (e.g. Pathways when predicting Disease) are gated out of undirected PPR/AA,
        #    while degree-1 and degree-0 cold-start nodes of the right type retain high compatibility!
        slot_cnt_np = np.zeros((self.R2, self.N), dtype=np.float32)
        np.add.at(slot_cnt_np, (r_orig, t_orig), 1.0)
        np.add.at(slot_cnt_np, (r_orig + self.R, h_orig), 1.0)
        self.slot_cnt = torch.from_numpy(slot_cnt_np).to(self.device)
        with torch.no_grad():
            slot_occ_T = (self.slot_cnt > 0).float().t()  # [N, 2R]
            self.homolog_slot_prob = torch.sparse.mm(self.S_text, slot_occ_T).t().contiguous()  # [2R, N]

    def _build_text_knn(self, name_embeddings, k: int, temp: float):
        with torch.no_grad():
            nm = torch.as_tensor(name_embeddings, dtype=torch.float32, device=self.device)
            nm = F.normalize(nm, dim=-1)
            knn_idx = torch.empty((self.N, k), dtype=torch.long, device=self.device)
            knn_sim = torch.empty((self.N, k), dtype=torch.float32, device=self.device)
            chunk = 4096
            for st in range(0, self.N, chunk):
                ed = min(st + chunk, self.N)
                sims = nm[st:ed] @ nm.t()
                ar = torch.arange(ed - st, device=self.device)
                sims[ar, ar + st] = float("-inf")
                vals, idx = torch.topk(sims, k=k, dim=1)
                knn_idx[st:ed] = idx
                knn_sim[st:ed] = vals.clamp(min=0.0)
                del sims

            pos_mask = (knn_sim > 0.15).float()
            logits = (knn_sim / max(temp, 1e-3)).masked_fill(pos_mask == 0, -1e9)
            w = torch.softmax(logits, dim=1) * pos_mask
            w = w / w.sum(dim=1, keepdim=True).clamp(min=1e-8)

            rows = torch.arange(self.N, device=self.device).unsqueeze(1).expand(self.N, k).reshape(-1)
            cols = knn_idx.reshape(-1)
            vals = w.reshape(-1)
            keep = vals > 0
            rows, cols, vals = rows[keep], cols[keep], vals[keep]

            S_text = (
                torch.sparse_coo_tensor(torch.stack([rows, cols], dim=0), vals, (self.N, self.N))
                .coalesce()
                .to_sparse_csr()
            )
            S_text_T = (
                torch.sparse_coo_tensor(torch.stack([cols, rows], dim=0), vals, (self.N, self.N))
                .coalesce()
                .to_sparse_csr()
            )
            return knn_idx, w, S_text, S_text_T

    def _is_undirected_edge(self, u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        if len(self.und_pair_keys) == 0:
            return torch.zeros_like(u, dtype=torch.bool)
        a = torch.minimum(u, v)
        b = torch.maximum(u, v)
        keys = a * self.N + b
        pos = torch.searchsorted(self.und_pair_keys, keys).clamp(max=len(self.und_pair_keys) - 1)
        return (u != v) & (self.und_pair_keys[pos] == keys)

    @torch.no_grad()
    def compute_static_channels(
        self,
        q_e: torch.Tensor,
        q_r: torch.Tensor,
        target_ans: torch.Tensor | None = None,
        cold_override_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return `[B, 11, N]` strictly non-negative structural/collaborative/homolog features."""
        B = len(q_e)
        dev = self.device
        ar = torch.arange(B, device=dev)

        c_flat = cold_override_mask.view(-1).bool() if cold_override_mask is not None else None
        q_active = (~c_flat[q_e]).float() if c_flat is not None else torch.ones(B, device=dev)
        any_active_q = bool(q_active.sum().item() > 0)

        has_t = target_ans is not None
        if any_active_q:
            if has_t:
                has_und = self._is_undirected_edge(q_e, target_ans).float()
                e_sym = has_und * self.deg_inv_sqrt[q_e] * self.deg_inv_sqrt[target_ans]
                e_rw_u2v = has_und * self.deg_inv[q_e]
                e_rw_v2u = has_und * self.deg_inv[target_ans]
                e_bin = has_und

            X0 = torch.zeros((self.N, B), dtype=torch.float32, device=dev)
            X0[q_e, ar] = q_active

            def step_sym(X: torch.Tensor) -> torch.Tensor:
                Y = torch.sparse.mm(self.M_sym, X)
                if has_t:
                    xu = X[q_e, ar].clone()
                    xv = X[target_ans, ar].clone()
                    Y[q_e, ar] -= e_sym * xv
                    Y[target_ans, ar] -= e_sym * xu
                return Y.clamp_(min=0.0)

            alpha = self.ppr_alpha
            X_sym1 = step_sym(X0)
            X_sym = X_sym1
            p_sym_2, p_sym_3 = None, None
            ppr_sym = torch.zeros_like(X0)
            decay = 1.0 - alpha
            for hop in range(2, self.ppr_k_sym + 1):
                X_sym = step_sym(X_sym)
                decay = decay * (1.0 - alpha)
                if hop == 2:
                    p_sym_2 = X_sym.clone()
                elif hop == 3:
                    p_sym_3 = X_sym.clone()
                ppr_sym.add_(X_sym, alpha=alpha * decay)
            if p_sym_3 is None:
                p_sym_3 = torch.zeros_like(X0)
            p_sym_2[q_e, ar] = 0.0
            p_sym_3[q_e, ar] = 0.0
            ppr_sym[q_e, ar] = 0.0

            def step_rw(X: torch.Tensor) -> torch.Tensor:
                Y = torch.sparse.mm(self.P_rw_T, X)
                if has_t:
                    xu = X[q_e, ar].clone()
                    xv = X[target_ans, ar].clone()
                    Y[target_ans, ar] -= e_rw_u2v * xu
                    Y[q_e, ar] -= e_rw_v2u * xv
                return Y.clamp_(min=0.0)

            X_rw = step_rw(X0)
            p_rw_2 = None
            ppr_rw = torch.zeros_like(X0)
            decay_rw = 1.0 - alpha
            for hop in range(2, self.ppr_k_rw + 1):
                X_rw = step_rw(X_rw)
                decay_rw = decay_rw * (1.0 - alpha)
                if hop == 2:
                    p_rw_2 = X_rw.clone()
                ppr_rw.add_(X_rw, alpha=alpha * decay_rw)
            p_rw_2[q_e, ar] = 0.0
            ppr_rw[q_e, ar] = 0.0

            X_aa1 = torch.sparse.mm(self.A_bin, X0)
            if has_t:
                X_aa1[target_ans, ar] -= e_bin * X0[q_e, ar]
                X_aa1[q_e, ar] -= e_bin * X0[target_ans, ar]
            X_aa1.clamp_(min=0.0).mul_(self.aa_weight.unsqueeze(1))
            aa_2hop = torch.sparse.mm(self.A_bin, X_aa1)
            if has_t:
                xu_aa = X_aa1[q_e, ar].clone()
                xv_aa = X_aa1[target_ans, ar].clone()
                aa_2hop[target_ans, ar] -= e_bin * xu_aa
                aa_2hop[q_e, ar] -= e_bin * xv_aa
            aa_2hop.clamp_(min=0.0)
            aa_2hop[q_e, ar] = 0.0
        else:
            z_empty = torch.zeros((self.N, B), dtype=torch.float32, device=dev)
            X_sym1 = p_sym_2 = p_sym_3 = ppr_sym = p_rw_2 = ppr_rw = aa_2hop = X0 = z_empty

        # Homolog Edge Transfer (sim_q, sim_a) + Relation-Specific 2-Hop & 3-Hop Collaborative Paths
        X0_knn_q = torch.zeros((self.N, B), dtype=torch.float32, device=dev)
        nb_idx = self.knn_idx[q_e]
        nb_w = self.knn_w[q_e]
        if c_flat is not None:
            nb_w = nb_w * (~c_flat[nb_idx]).float()
        col_rep = ar.unsqueeze(1).expand_as(nb_idx)
        X0_knn_q.index_put_((nb_idx.reshape(-1), col_rep.reshape(-1)), nb_w.reshape(-1), accumulate=True)
        X0_knn_q[q_e, ar] = 0.0

        sim_q = torch.zeros((self.N, B), dtype=torch.float32, device=dev)
        W_1hop_bin = torch.zeros((self.N, B), dtype=torch.float32, device=dev)
        W_1hop_norm = torch.zeros((self.N, B), dtype=torch.float32, device=dev)
        any_to_qr = torch.zeros((self.N, B), dtype=torch.float32, device=dev)
        rel_3hop_collab = torch.zeros((self.N, B), dtype=torch.float32, device=dev)

        if any_active_q and c_flat is not None:
            X_sym1 = X_sym1.clone()
            X_sym1[c_flat, :] = 0.0

        for rr in torch.unique(q_r).tolist():
            m = torch.where(q_r == rr)[0]
            sp_bin = self.rel_T_bin[rr]
            sp_norm_T = self.rel_T_norm[rr]
            sp_norm_F = self.rel_F_norm[rr]
            if sp_bin._nnz() == 0:
                continue

            sim_q[:, m] = torch.sparse.mm(sp_bin, X0_knn_q[:, m].contiguous())

            if any_active_q:
                ar_m = torch.arange(len(m), device=dev)
                x0_m = X0[:, m].contiguous()
                wb = torch.sparse.mm(sp_bin, x0_m)
                wn = torch.sparse.mm(sp_norm_T, x0_m)
                if has_t:
                    wb[target_ans[m], ar_m] = 0.0
                    wn[target_ans[m], ar_m] = 0.0
                if c_flat is not None:
                    wb[c_flat, :] = 0.0
                    wn[c_flat, :] = 0.0
                W_1hop_bin[:, m] = wb
                W_1hop_norm[:, m] = wn

                any_to_qr[:, m] = torch.sparse.mm(sp_norm_T, X_sym1[:, m].contiguous())

                co_q = torch.sparse.mm(sp_norm_F, wn)
                co_q[q_e[m], ar_m] = 0.0
                if c_flat is not None:
                    co_q[c_flat, :] = 0.0
                rel_3hop_collab[:, m] = torch.sparse.mm(sp_norm_T, co_q)

        if any_active_q:
            sim_a = torch.sparse.mm(self.S_text, W_1hop_bin)
            sim_a[q_e, ar] = 0.0
            qr_to_any = step_sym(W_1hop_norm)
            qr_to_any[q_e, ar] = 0.0
            any_to_qr[q_e, ar] = 0.0
            rel_3hop_collab[q_e, ar] = 0.0
        else:
            z_e = torch.zeros_like(sim_q)
            sim_a = qr_to_any = z_e
        sim_q[q_e, ar] = 0.0

        if c_flat is not None:
            if any_active_q:
                p_sym_2[c_flat, :] = 0.0
                p_sym_3[c_flat, :] = 0.0
                ppr_sym[c_flat, :] = 0.0
                p_rw_2[c_flat, :] = 0.0
                ppr_rw[c_flat, :] = 0.0
                aa_2hop[c_flat, :] = 0.0
                any_to_qr[c_flat, :] = 0.0
                qr_to_any[c_flat, :] = 0.0
                rel_3hop_collab[c_flat, :] = 0.0
            sim_q[c_flat, :] = 0.0

        # Gate undirected relation-agnostic channels (p_sym, p_rw, aa, qr_to_any) by P_type(q_r, v)
        # using LOO slot count so degree-1 targets and negatives share identical homolog fallback!
        # `use_ptype=False` is the paper's ablation: skip the gate entirely (and skip computing it,
        # which saves a [B, N] allocation).
        if self.use_ptype:
            cnt_loo = self.slot_cnt[q_r].clone()  # [B, N]
            if has_t:
                cnt_loo[ar, target_ans] = (cnt_loo[ar, target_ans] - 1.0).clamp_(min=0.0)
            if c_flat is not None:
                cnt_loo[:, c_flat] = 0.0
            p_type = torch.maximum((cnt_loo > 0).float(), self.homolog_slot_prob[q_r])  # [B, N] in [0, 1]
            p_type_T = p_type.t()  # [N, B]

            p_sym_2 = p_sym_2 * p_type_T
            p_sym_3 = p_sym_3 * p_type_T
            ppr_sym = ppr_sym * p_type_T
            p_rw_2 = p_rw_2 * p_type_T
            ppr_rw = ppr_rw * p_type_T
            aa_2hop = aa_2hop * p_type_T
            qr_to_any = qr_to_any * p_type_T

        return torch.stack(
            [
                p_sym_2.t(),
                p_sym_3.t(),
                ppr_sym.t(),
                p_rw_2.t(),
                ppr_rw.t(),
                aa_2hop.t(),
                any_to_qr.t(),
                qr_to_any.t(),
                rel_3hop_collab.t(),
                sim_q.t(),
                sim_a.t(),
            ],
            dim=1,
        )


class NeuralMetapathScorer(nn.Module):
    """Non-negative Monotonic Bayesian Log-Linear Product-of-Experts Scorer over 11 Leave-Target-Out Channels."""

    def __init__(self, num_rels2: int, num_metapath_heads: int = 0, num_static_channels: int = 11, channels=None):
        super().__init__()
        self.active_channels = list(range(int(num_static_channels))) if channels is None else [int(c) for c in channels]
        self.R2 = int(num_rels2)
        self.L = 0
        self.C_static = int(num_static_channels)

        self.log_scale = nn.Parameter(torch.full((self.R2, self.C_static), 4.6))  # exp(4.6) ~= 100
        # Parameterize via softplus(raw_weights) so every evidence channel has strictly >= 0 weight!
        # softplus(-1.8) ~= 0.15
        self.raw_weights = nn.Parameter(torch.full((self.R2, self.C_static), -1.8))

    @property
    def channel_weights(self) -> torch.Tensor:
        return F.softplus(self.raw_weights)

    def forward(
        self,
        engine: StructuralPairwiseEngine,
        q_e: torch.Tensor,
        q_r: torch.Tensor,
        target_ans: torch.Tensor | None = None,
        cold_override_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        static_feats = engine.compute_static_channels(
            q_e, q_r, target_ans=target_ans, cold_override_mask=cold_override_mask
        )  # [B, 11, N], no_grad
        scales_all = torch.exp(self.log_scale[q_r].clamp(0.0, 8.5))  # [B, 11]
        weights_all = F.softplus(self.raw_weights[q_r])               # [B, 11] >= 0

        out = torch.zeros((len(q_r), static_feats.shape[2]), dtype=torch.float32, device=static_feats.device)
        for c in self.active_channels:
            sc = scales_all[:, c : c + 1]
            wc = weights_all[:, c : c + 1]
            out = out + wc * torch.log1p(sc * static_feats[:, c, :])
        return out
