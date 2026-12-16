"""Compact 4-Channel Leave-Target-Out Graph-Path Expert.

Distills structural evidence into 4 complementary, zero-leakage operators:
  0: aa_2hop    - Adamic-Adar 2-hop common neighbors (type-gated)
  1: ppr_sym    - Multi-hop symmetric Personalized PageRank k >= 2 (type-gated)
  2: rel_collab - 3-hop relation-aware collaborative filtering + 2-hop bridge
  3: text_hom   - 1-hop neighbor edge transfer via intrinsic name-similarity S_text
"""
from __future__ import annotations

import warnings

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

warnings.filterwarnings("ignore", message="Sparse CSR tensor support is in beta state")


class CompactPathEngine:
    """Precomputes fast low-VRAM CSR operators strictly from `train_data` + `name_embeddings`."""

    NUM_CHANNELS = 4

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
        ppr_k: int = 6,
        use_ptype: bool = True,
    ):
        self.N = int(num_nodes)
        self.R = int(num_rels)
        self.R2 = self.R * 2
        self.device = torch.device(device)
        self.ppr_alpha = float(ppr_alpha)
        self.ppr_k = int(ppr_k)
        self.use_ptype = bool(use_ptype)

        tr = np.asarray(train_data, dtype=np.int64)
        h_orig, r_orig, t_orig = tr[:, 0], tr[:, 1], tr[:, 2]

        # 1. Undirected loopless operators (for Adamic-Adar and PPR)
        off = h_orig != t_orig
        u_min = np.minimum(h_orig[off], t_orig[off])
        v_max = np.maximum(h_orig[off], t_orig[off])
        und_keys = np.unique(u_min * self.N + v_max)
        u_und, v_und = und_keys // self.N, und_keys % self.N

        rows_und = np.concatenate([u_und, v_und])
        cols_und = np.concatenate([v_und, u_und])
        deg_und = np.bincount(rows_und, minlength=self.N).astype(np.float32)
        deg_safe = np.maximum(deg_und, 1.0)

        self.und_pair_keys = torch.from_numpy(und_keys).long().to(self.device)
        self.deg_und_t = torch.from_numpy(deg_und).float().to(self.device)
        self.deg_inv_sqrt = torch.from_numpy(deg_safe ** -0.5).float().to(self.device)

        idx_und = torch.from_numpy(np.stack([rows_und, cols_und], axis=0)).long().to(self.device)
        vals_sym = torch.from_numpy((deg_safe[rows_und] * deg_safe[cols_und]) ** -0.5).float().to(self.device)
        self.M_sym = torch.sparse_coo_tensor(idx_und, vals_sym, (self.N, self.N)).coalesce().to_sparse_csr()

        vals_bin = torch.ones(len(rows_und), dtype=torch.float32, device=self.device)
        self.A_bin = torch.sparse_coo_tensor(idx_und, vals_bin, (self.N, self.N)).coalesce().to_sparse_csr()
        aa_w = np.where(deg_und > 1.0, 1.0 / np.log(np.maximum(deg_und, 2.0)), 0.0).astype(np.float32)
        self.aa_weight = torch.from_numpy(aa_w).float().to(self.device)

        # 2. Per-relation directed operators (for 3-hop collab + 2-hop bridge + Text-KNN copy)
        self.rel_T_norm = []
        self.rel_F_norm = []
        self.rel_T_bin = []
        all_src = np.concatenate([h_orig, t_orig])
        all_dst = np.concatenate([t_orig, h_orig])
        all_rel = np.concatenate([r_orig, r_orig + self.R])

        for rr in range(self.R2):
            m = (all_rel == rr) & (all_src != all_dst)
            if not m.any():
                empty = torch.sparse_coo_tensor(
                    torch.zeros((2, 0), dtype=torch.long, device=self.device),
                    torch.zeros((0,), dtype=torch.float32, device=self.device),
                    (self.N, self.N),
                ).coalesce()
                self.rel_T_norm.append(empty)
                self.rel_F_norm.append(empty)
                self.rel_T_bin.append(empty)
                continue
            rkeys = np.unique(all_src[m] * self.N + all_dst[m])
            sr, dr = rkeys // self.N, rkeys % self.N
            d_out = np.maximum(np.bincount(sr, minlength=self.N).astype(np.float32), 1.0)
            d_in = np.maximum(np.bincount(dr, minlength=self.N).astype(np.float32), 1.0)
            w_norm = ((d_out[sr] * d_in[dr]) ** -0.5).astype(np.float32)
            w_bin = (1.0 / d_out[sr]).astype(np.float32)

            idx_T = torch.from_numpy(np.stack([dr, sr], axis=0)).long().to(self.device)
            idx_F = torch.from_numpy(np.stack([sr, dr], axis=0)).long().to(self.device)
            self.rel_T_norm.append(
                torch.sparse_coo_tensor(idx_T, torch.from_numpy(w_norm).to(self.device), (self.N, self.N))
                .coalesce()
                .to_sparse_csr()
            )
            self.rel_F_norm.append(
                torch.sparse_coo_tensor(idx_F, torch.from_numpy(w_norm).to(self.device), (self.N, self.N))
                .coalesce()
                .to_sparse_csr()
            )
            self.rel_T_bin.append(
                torch.sparse_coo_tensor(idx_T, torch.from_numpy(w_bin).to(self.device), (self.N, self.N))
                .coalesce()
                .to_sparse_csr()
            )

        # 3. Zero-diagonal intrinsic Text-KNN graph S_text [N, N]
        self.knn_k = min(int(knn_k), self.N - 1)
        self.knn_idx, self.knn_w, self.S_text = self._build_text_knn(name_embeddings, self.knn_k, float(knn_temp))

        # 4. Entity-type compatibility gate P_type(q_r, v)
        slot_cnt_np = np.zeros((self.R2, self.N), dtype=np.float32)
        np.add.at(slot_cnt_np, (r_orig, t_orig), 1.0)
        np.add.at(slot_cnt_np, (r_orig + self.R, h_orig), 1.0)
        self.slot_cnt = torch.from_numpy(slot_cnt_np).to(self.device)
        with torch.no_grad():
            slot_occ_T = (self.slot_cnt > 0).float().t()
            self.homolog_slot_prob = torch.sparse.mm(self.S_text, slot_occ_T).t().contiguous()

    def _build_text_knn(self, name_embeddings, k: int, temp: float):
        with torch.no_grad():
            nm = F.normalize(torch.as_tensor(name_embeddings, dtype=torch.float32, device=self.device), dim=-1)
            knn_idx = torch.empty((self.N, k), dtype=torch.long, device=self.device)
            knn_sim = torch.empty((self.N, k), dtype=torch.float32, device=self.device)
            chunk = 2048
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
            S_text = (
                torch.sparse_coo_tensor(
                    torch.stack([rows[keep], cols[keep]], dim=0), vals[keep], (self.N, self.N)
                )
                .coalesce()
                .to_sparse_csr()
            )
            return knn_idx, w, S_text

    def _is_undirected_edge(self, u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        if len(self.und_pair_keys) == 0:
            return torch.zeros_like(u, dtype=torch.bool)
        a, b = torch.minimum(u, v), torch.maximum(u, v)
        keys = a * self.N + b
        pos = torch.searchsorted(self.und_pair_keys, keys).clamp(max=len(self.und_pair_keys) - 1)
        return (u != v) & (self.und_pair_keys[pos] == keys)

    @torch.no_grad()
    def compute_channels(
        self,
        q_e: torch.Tensor,
        q_r: torch.Tensor,
        target_ans: torch.Tensor | None = None,
        cold_override_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return `[B, 4, N]` strictly non-negative Leave-Target-Out path features."""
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
                e_bin = has_und

            X0 = torch.zeros((self.N, B), dtype=torch.float32, device=dev)
            X0[q_e, ar] = q_active

            # Channel 1: Multi-hop PPR (k >= 2)
            def step_sym(X: torch.Tensor) -> torch.Tensor:
                Y = torch.sparse.mm(self.M_sym, X)
                if has_t:
                    xu, xv = X[q_e, ar].clone(), X[target_ans, ar].clone()
                    Y[q_e, ar] -= e_sym * xv
                    Y[target_ans, ar] -= e_sym * xu
                return Y.clamp_(min=0.0)

            alpha = self.ppr_alpha
            X_sym1 = step_sym(X0)
            X_sym = X_sym1
            ppr_sym = torch.zeros_like(X0)
            decay = 1.0 - alpha
            for _ in range(2, self.ppr_k + 1):
                X_sym = step_sym(X_sym)
                decay = decay * (1.0 - alpha)
                ppr_sym.add_(X_sym, alpha=alpha * decay)
            ppr_sym[q_e, ar] = 0.0

            # Channel 0: 2-hop Adamic-Adar
            X_aa1 = torch.sparse.mm(self.A_bin, X0)
            if has_t:
                X_aa1[target_ans, ar] -= e_bin * X0[q_e, ar]
                X_aa1[q_e, ar] -= e_bin * X0[target_ans, ar]
            X_aa1.clamp_(min=0.0).mul_(self.aa_weight.unsqueeze(1))
            aa_2hop = torch.sparse.mm(self.A_bin, X_aa1)
            if has_t:
                xu_aa, xv_aa = X_aa1[q_e, ar].clone(), X_aa1[target_ans, ar].clone()
                aa_2hop[target_ans, ar] -= e_bin * xu_aa
                aa_2hop[q_e, ar] -= e_bin * xv_aa
            aa_2hop.clamp_(min=0.0)
            aa_2hop[q_e, ar] = 0.0
        else:
            z_empty = torch.zeros((self.N, B), dtype=torch.float32, device=dev)
            X_sym1 = ppr_sym = aa_2hop = X0 = z_empty

        # Channel 2 (rel_collab) & Channel 3 (text_hom = sim_q + sim_a)
        X0_knn_q = torch.zeros((self.N, B), dtype=torch.float32, device=dev)
        nb_idx, nb_w = self.knn_idx[q_e], self.knn_w[q_e]
        if c_flat is not None:
            nb_w = nb_w * (~c_flat[nb_idx]).float()
        col_rep = ar.unsqueeze(1).expand_as(nb_idx)
        X0_knn_q.index_put_((nb_idx.reshape(-1), col_rep.reshape(-1)), nb_w.reshape(-1), accumulate=True)
        X0_knn_q[q_e, ar] = 0.0

        sim_q = torch.zeros((self.N, B), dtype=torch.float32, device=dev)
        W_1hop_bin = torch.zeros((self.N, B), dtype=torch.float32, device=dev)
        rel_collab = torch.zeros((self.N, B), dtype=torch.float32, device=dev)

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

                any_to_qr = torch.sparse.mm(sp_norm_T, X_sym1[:, m].contiguous())
                co_q = torch.sparse.mm(sp_norm_F, wn)
                co_q[q_e[m], ar_m] = 0.0
                if c_flat is not None:
                    co_q[c_flat, :] = 0.0
                rel_3hop = torch.sparse.mm(sp_norm_T, co_q)
                rel_collab[:, m] = rel_3hop + 0.5 * any_to_qr

        if any_active_q:
            sim_a = torch.sparse.mm(self.S_text, W_1hop_bin)
            sim_a[q_e, ar] = 0.0
            rel_collab[q_e, ar] = 0.0
        else:
            sim_a = torch.zeros_like(sim_q)
        sim_q[q_e, ar] = 0.0
        text_hom = sim_q + sim_a

        if c_flat is not None:
            if any_active_q:
                aa_2hop[c_flat, :] = 0.0
                ppr_sym[c_flat, :] = 0.0
                rel_collab[c_flat, :] = 0.0
            text_hom[c_flat, :] = 0.0

        # Apply zero-leakage entity-type gate P_type(q_r, v) to undirected channels
        if self.use_ptype:
            cnt_loo = self.slot_cnt[q_r].clone()
            if has_t:
                cnt_loo[ar, target_ans] = (cnt_loo[ar, target_ans] - 1.0).clamp_(min=0.0)
            if c_flat is not None:
                cnt_loo[:, c_flat] = 0.0
            p_type_T = torch.maximum((cnt_loo > 0).float(), self.homolog_slot_prob[q_r]).t()

            aa_2hop = aa_2hop * p_type_T
            ppr_sym = ppr_sym * p_type_T

        return torch.stack([aa_2hop.t(), ppr_sym.t(), rel_collab.t(), text_hom.t()], dim=1)


class PathExpertScorer(nn.Module):
    """Lightweight non-negative log-linear scorer over the 4 Leave-Target-Out channels,
    with zero-leakage intrinsic homolog path imputation for degree-0 candidates.
    """

    def __init__(
        self,
        num_rels2: int,
        num_channels: int = CompactPathEngine.NUM_CHANNELS,
        homolog_impute: bool = True,
    ):
        super().__init__()
        self.homolog_impute = bool(homolog_impute)
        self.raw_weights = nn.Parameter(torch.full((int(num_rels2), int(num_channels)), -1.8))
        self.log_scale = nn.Parameter(torch.full((1, int(num_channels)), 4.6))

    @property
    def channel_weights(self) -> torch.Tensor:
        return F.softplus(self.raw_weights)

    def forward(
        self,
        engine: CompactPathEngine,
        q_e: torch.Tensor,
        q_r: torch.Tensor,
        target_ans: torch.Tensor | None = None,
        cold_override_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        feats = engine.compute_channels(q_e, q_r, target_ans=target_ans, cold_override_mask=cold_override_mask)
        scales = torch.exp(self.log_scale.clamp(0.0, 8.5)).unsqueeze(-1)  # [1, C, 1]
        weights = F.softplus(self.raw_weights[q_r]).unsqueeze(-1)          # [B, C, 1]
        s_path = (weights * torch.log1p(scales * feats)).sum(dim=1)
        if self.homolog_impute:
            unseen = (
                cold_override_mask.view(-1).bool()
                if cold_override_mask is not None
                else (engine.deg_und_t == 0)
            )
            if unseen.any():
                s_seen = s_path.masked_fill(unseen.unsqueeze(0), 0.0)
                hom_path = torch.sparse.mm(engine.S_text, s_seen.t()).t()
                s_path = torch.where(unseen.unsqueeze(0), s_path + hom_path, s_path)
        return s_path
