#!/usr/bin/env python3
"""RED-GNN (Zhang & Yao, WWW 2022) — Modern Path-Based GNN Baseline for P1.4.

Query-dependent relational digraph message passing with progressive propagation
and relation-conditioned attention, evaluated under the exact same dataset splits
and full filtered ranking protocol as `baselines_kge/run_kge.py`.

Usage:
  python -m baselines_kge.run_redgnn --data kegg50k --seed 42 --save_ranks --tag _a100
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from baselines_kge.run_kge import FilterIndex, slice_rows  # noqa: E402
from fuselinker_plus import data as fdata  # noqa: E402

OUT_DIR = ROOT / "baselines_kge" / "out"
RANKS_DIR = OUT_DIR / "ranks"


class CSRGraph:
    """GPU-resident CSR adjacency for fast vectorized frontier expansion."""

    def __init__(self, num_nodes: int, recip_triples: np.ndarray, device: torch.device, max_deg: int = 0):
        self.num_nodes = num_nodes
        h = recip_triples[:, 0]
        r = recip_triples[:, 1]
        t = recip_triples[:, 2]
        order = np.argsort(h, kind="mergesort")
        h, r, t = h[order], r[order], t[order]

        if max_deg > 0:
            # Cap per-node fanout deterministically (strided subsample) for massive graphs like PrimeKG
            counts = np.bincount(h, minlength=num_nodes)
            starts = np.zeros(num_nodes + 1, dtype=np.int64)
            np.cumsum(counts, out=starts[1:])
            keep_h, keep_r, keep_t = [], [], []
            rng = np.random.RandomState(42)
            for u in range(num_nodes):
                s, e = starts[u], starts[u + 1]
                c = e - s
                if c == 0:
                    continue
                if c <= max_deg:
                    keep_h.append(h[s:e])
                    keep_r.append(r[s:e])
                    keep_t.append(t[s:e])
                else:
                    sel = s + np.sort(rng.choice(c, max_deg, replace=False))
                    keep_h.append(h[sel])
                    keep_r.append(r[sel])
                    keep_t.append(t[sel])
            h = np.concatenate(keep_h)
            r = np.concatenate(keep_r)
            t = np.concatenate(keep_t)

        counts = np.bincount(h, minlength=num_nodes)
        indptr = np.zeros(num_nodes + 1, dtype=np.int64)
        np.cumsum(counts, out=indptr[1:])
        self.indptr = torch.as_tensor(indptr, dtype=torch.long, device=device)
        self.deg = torch.as_tensor(counts, dtype=torch.long, device=device)
        self.nbr_t = torch.as_tensor(t, dtype=torch.long, device=device)
        self.nbr_r = torch.as_tensor(r, dtype=torch.long, device=device)

    def expand(
        self,
        b_idx: torch.Tensor,
        u_idx: torch.Tensor,
        q_h: torch.Tensor | None = None,
        q_r: torch.Tensor | None = None,
        q_t: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Expand all outgoing edges from active (b_idx, u_idx) frontier pairs.

        Returns (edge_b, edge_src_pos, edge_rel, edge_dst_node).
        """
        degs = self.deg[u_idx]
        total_e = int(degs.sum().item())
        if total_e == 0:
            empty = torch.empty(0, dtype=torch.long, device=u_idx.device)
            return empty, empty, empty, empty

        src_pos = torch.repeat_interleave(torch.arange(len(u_idx), device=u_idx.device), degs)
        starts = self.indptr[u_idx]
        cum = torch.cumsum(degs, dim=0) - degs
        offsets = torch.arange(total_e, device=u_idx.device) - torch.repeat_interleave(cum, degs)
        edge_idx = torch.repeat_interleave(starts, degs) + offsets

        edge_b = b_idx[src_pos]
        edge_r = self.nbr_r[edge_idx]
        edge_t = self.nbr_t[edge_idx]

        if q_h is not None and q_r is not None and q_t is not None:
            # Drop the direct training query edge (h, r, t) to prevent target leakage
            edge_u = u_idx[src_pos]
            is_query = (edge_u == q_h[edge_b]) & (edge_r == q_r[edge_b]) & (edge_t == q_t[edge_b])
            if is_query.any():
                keep = ~is_query
                edge_b = edge_b[keep]
                src_pos = src_pos[keep]
                edge_r = edge_r[keep]
                edge_t = edge_t[keep]

        return edge_b, src_pos, edge_r, edge_t


class REDGNNLayer(nn.Module):
    def __init__(self, num_rels_recip: int, dim: int, attn_dim: int = 32, dropout: float = 0.2):
        super().__init__()
        self.rel_emb = nn.Embedding(num_rels_recip, dim)
        self.q_rel_emb = nn.Embedding(num_rels_recip, dim)
        self.Ws = nn.Linear(dim, attn_dim, bias=False)
        self.Wr = nn.Linear(dim, attn_dim, bias=False)
        self.Wq = nn.Linear(dim, attn_dim, bias=False)
        self.wa = nn.Linear(attn_dim, 1, bias=False)
        self.W_upd = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)
        self.drop = nn.Dropout(dropout)
        nn.init.xavier_uniform_(self.rel_emb.weight)
        nn.init.xavier_uniform_(self.q_rel_emb.weight)

    def forward(
        self,
        h_prev: torch.Tensor,
        b_prev: torch.Tensor,
        u_prev: torch.Tensor,
        q_r: torch.Tensor,
        csr: CSRGraph,
        num_nodes: int,
        q_h: torch.Tensor | None = None,
        q_t: torch.Tensor | None = None,
        max_frontier: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        edge_b, src_pos, edge_r, edge_t = csr.expand(b_prev, u_prev, q_h=q_h, q_r=q_r, q_t=q_t)
        if len(edge_b) == 0:
            return h_prev, b_prev, u_prev

        h_src = h_prev[src_pos]
        r_vec = self.rel_emb(edge_r)
        q_vec = self.q_rel_emb(q_r[edge_b])
        attn = torch.sigmoid(self.wa(F.relu(self.Ws(h_src) + self.Wr(r_vec) + self.Wq(q_vec))))
        msg = attn * (h_src + r_vec)

        # Deduplicate destination (b, v) pairs via packed 64-bit key
        keys = edge_b * num_nodes + edge_t
        prev_keys = b_prev * num_nodes + u_prev
        all_keys = torch.cat([prev_keys, keys], dim=0)
        uniq_keys, inv = torch.unique(all_keys, return_inverse=True)

        n_uniq = len(uniq_keys)
        inv_prev = inv[: len(prev_keys)]
        inv_edge = inv[len(prev_keys) :]

        agg = torch.zeros(n_uniq, h_prev.size(1), device=h_prev.device, dtype=msg.dtype)
        agg.index_add_(0, inv_edge, msg)

        # Residual self-loop from previous frontier
        res = torch.zeros_like(agg)
        res.index_copy_(0, inv_prev, h_prev)

        h_next = self.norm(res + self.drop(F.gelu(self.W_upd(agg))))
        b_next = torch.div(uniq_keys, num_nodes, rounding_mode="floor")
        u_next = uniq_keys % num_nodes

        if max_frontier > 0 and n_uniq > max_frontier:
            # Keep top-norm nodes per frontier if memory-bounded
            scores_norm = h_next.detach().norm(dim=1)
            _, keep = torch.topk(scores_norm, max_frontier, sorted=False)
            h_next = h_next[keep]
            b_next = b_next[keep]
            u_next = u_next[keep]

        return h_next, b_next, u_next


class REDGNN(nn.Module):
    def __init__(self, num_nodes: int, num_rels_recip: int, dim: int = 64, layers: int = 3, dropout: float = 0.2):
        super().__init__()
        self.num_nodes = num_nodes
        self.dim = dim
        self.init_rel = nn.Embedding(num_rels_recip, dim)
        nn.init.xavier_uniform_(self.init_rel.weight)
        self.layers = nn.ModuleList(
            [REDGNNLayer(num_rels_recip, dim, attn_dim=max(dim // 2, 16), dropout=dropout) for _ in range(layers)]
        )
        self.out_head = nn.Linear(dim, 1)
        self.unreached_bias = nn.Parameter(torch.tensor(-5.0))

    def score_all(
        self,
        q_h: torch.Tensor,
        q_r: torch.Tensor,
        csr: CSRGraph,
        q_t: torch.Tensor | None = None,
        max_frontier: int = 0,
    ) -> torch.Tensor:
        B = len(q_h)
        b_cur = torch.arange(B, device=q_h.device)
        u_cur = q_h
        h_cur = self.init_rel(q_r)

        for layer in self.layers:
            h_cur, b_cur, u_cur = layer(
                h_cur, b_cur, u_cur, q_r, csr, self.num_nodes,
                q_h=q_h if self.training else None,
                q_t=q_t if self.training else None,
                max_frontier=max_frontier,
            )

        node_scores = self.out_head(h_cur).squeeze(-1)
        scores = self.unreached_bias.expand(B, self.num_nodes).clone()
        scores[b_cur, u_cur] = node_scores
        return scores


@torch.no_grad()
def evaluate_redgnn(
    model: REDGNN,
    csr: CSRGraph,
    triples: np.ndarray,
    fidx: FilterIndex,
    R: int,
    device: torch.device,
    batch_size: int = 32,
    max_frontier: int = 0,
) -> np.ndarray:
    model.eval()
    E = len(triples)
    tt = torch.as_tensor(np.asarray(triples, dtype=np.int64), dtype=torch.long, device=device)
    ranks = np.empty(2 * E, dtype=np.float64)
    for side in (0, 1):
        for s in range(0, E, batch_size):
            b = tt[s : s + batch_size]
            B = len(b)
            q_e, q_r, ans = (b[:, 2], b[:, 1] + R, b[:, 0]) if side == 0 else (b[:, 0], b[:, 1], b[:, 2])
            sc = model.score_all(q_e, q_r, csr, max_frontier=max_frontier).float()
            tgt = sc.gather(1, ans.view(-1, 1))
            q0 = side * E + s
            rows_f, cols_f = fidx.rows_cols(q0, q0 + B)
            if len(rows_f):
                sc[rows_f.to(device), cols_f.to(device)] = float("-inf")
            gt = (sc > tgt).sum(1).double()
            eq = (sc == tgt).sum(1).double() - 1.0
            ranks[q0 : q0 + B] = (1.0 + gt + 0.5 * eq.clamp_min(0.0)).cpu().numpy()
    return ranks


def default_redgnn_cfg(ds: str) -> dict:
    return {
        "kegg50k": dict(dim=64, layers=3, batch=64, eval_batch=64, max_epochs=30, eval_every=3, patience=4, max_deg=0, max_frontier=0, steps_per_epoch=0, valid_subset=0),
        "hetionet_aligned": dict(dim=64, layers=3, batch=32, eval_batch=32, max_epochs=15, eval_every=3, patience=3, max_deg=128, max_frontier=150000, steps_per_epoch=1000, valid_subset=0),
        "suppkg_v1": dict(dim=64, layers=3, batch=32, eval_batch=32, max_epochs=15, eval_every=3, patience=3, max_deg=128, max_frontier=150000, steps_per_epoch=1000, valid_subset=0),
        "primekg": dict(dim=64, layers=3, batch=16, eval_batch=32, max_epochs=4, eval_every=1, patience=2, max_deg=64, max_frontier=120000, steps_per_epoch=1500, valid_subset=0),
    }.get(ds, dict(dim=64, layers=3, batch=32, eval_batch=32, max_epochs=15, eval_every=3, patience=3, max_deg=128, max_frontier=150000, steps_per_epoch=1000, valid_subset=0))


def main() -> None:
    ap = argparse.ArgumentParser(description="RED-GNN Path-Based GNN Baseline (P1.4)")
    ap.add_argument("--data", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dim", type=int, default=None)
    ap.add_argument("--layers", type=int, default=None)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--batch", type=int, default=None)
    ap.add_argument("--eval_batch", type=int, default=None)
    ap.add_argument("--max_epochs", type=int, default=None)
    ap.add_argument("--eval_every", type=int, default=None)
    ap.add_argument("--patience", type=int, default=None)
    ap.add_argument("--max_deg", type=int, default=None)
    ap.add_argument("--max_frontier", type=int, default=None)
    ap.add_argument("--steps_per_epoch", type=int, default=None)
    ap.add_argument("--valid_subset", type=int, default=None)
    ap.add_argument("--test_subset", type=int, default=0)
    ap.add_argument("--save_ranks", action="store_true")
    ap.add_argument("--tag", default="_a100_p14")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()

    if args.selftest:
        dev = torch.device("cpu")
        N, R = 60, 4
        rng = np.random.RandomState(0)
        tr = np.stack([rng.randint(0, N, 200), rng.randint(0, R, 200), rng.randint(0, N, 200)], axis=1)
        recip = np.concatenate([tr, np.stack([tr[:, 2], tr[:, 1] + R, tr[:, 0]], 1)], 0)
        csr = CSRGraph(N, recip, dev, max_deg=32)
        m = REDGNN(N, 2 * R, dim=16, layers=3).to(dev)
        b = torch.as_tensor(recip[:8], dtype=torch.long)
        sc = m.score_all(b[:, 0], b[:, 1], csr, q_t=b[:, 2])
        loss = F.cross_entropy(sc, b[:, 2])
        loss.backward()
        fidx = FilterIndex(tr[:10], tr)
        ranks = evaluate_redgnn(m, csr, tr[:10], fidx, R, dev, batch_size=4)
        print(f"[RED-GNN SELFTEST OK] score={tuple(sc.shape)} loss={loss.item():.4f} mrr={(1/ranks).mean():.4f}")
        return

    cfg = default_redgnn_cfg(args.data)
    for k, v in cfg.items():
        if getattr(args, k, None) is None:
            setattr(args, k, v)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    kg = fdata.load_kg(args.data)
    N, R = kg.num_nodes, kg.num_rels
    train = np.asarray(kg.train_data, dtype=np.int64)
    recip = np.concatenate([train, np.stack([train[:, 2], train[:, 1] + R, train[:, 0]], 1)], 0)
    csr = CSRGraph(N, recip, device, max_deg=args.max_deg)
    recip_t = torch.as_tensor(recip, dtype=torch.long, device=device)

    valid = np.asarray(kg.valid_data, dtype=np.int64)
    if args.valid_subset and len(valid) > args.valid_subset:
        idx = np.random.RandomState(0).choice(len(valid), args.valid_subset, replace=False)
        valid = valid[np.sort(idx)]
    test = np.asarray(kg.test_data, dtype=np.int64)
    if args.test_subset and len(test) > args.test_subset:
        idx = np.random.RandomState(0).choice(len(test), args.test_subset, replace=False)
        test = test[np.sort(idx)]

    f_valid = FilterIndex(valid, kg.total_data)
    f_test = FilterIndex(test, kg.total_data)

    model = REDGNN(N, 2 * R, dim=args.dim, layers=args.layers, dropout=args.dropout).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    print(
        f"[RED-GNN] data={kg.name} N={N} R={R} seed={args.seed} dim={args.dim} L={args.layers} "
        f"batch={args.batch} max_deg={args.max_deg} valid={len(valid)} test={len(test)}",
        flush=True,
    )

    t0 = time.time()
    best_mrr, best_ep, best_state, bad = -1.0, 0, None, 0
    for ep in range(1, args.max_epochs + 1):
        model.train()
        perm = torch.randperm(len(recip_t), device=device)
        n_batches = (len(perm) + args.batch - 1) // args.batch
        if args.steps_per_epoch > 0:
            n_batches = min(n_batches, args.steps_per_epoch)
        ep_loss = 0.0
        for step in range(n_batches):
            b = recip_t[perm[step * args.batch : (step + 1) * args.batch]]
            sc = model.score_all(b[:, 0], b[:, 1], csr, q_t=b[:, 2], max_frontier=args.max_frontier)
            loss = F.cross_entropy(sc, b[:, 2])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ep_loss += float(loss.item())
        ep_loss /= max(n_batches, 1)

        if ep % args.eval_every == 0 or ep == args.max_epochs:
            vr = evaluate_redgnn(
                model, csr, valid, f_valid, R, device,
                batch_size=args.eval_batch, max_frontier=args.max_frontier,
            )
            vmrr = float((1.0 / vr).mean())
            print(f"[RED-GNN {kg.name}] ep {ep:02d}/{args.max_epochs} loss={ep_loss:.4f} valid_MRR={vmrr:.4f}", flush=True)
            if vmrr > best_mrr:
                best_mrr, best_ep, bad = vmrr, ep, 0
                best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
            else:
                bad += 1
                if bad >= args.patience:
                    break

    train_time = round(time.time() - t0, 1)
    if best_state is not None:
        model.load_state_dict(best_state)
    test_ranks = evaluate_redgnn(
        model, csr, test, f_test, R, device,
        batch_size=args.eval_batch, max_frontier=args.max_frontier,
    )
    rows = slice_rows(test_ranks, test, kg.train_degree)
    c4 = next(r for r in rows if r["slice"] == "c4_overall")
    peak_vram = round(torch.cuda.max_memory_allocated(device) / 1e6, 1) if device.type == "cuda" else 0.0
    print(
        f"[RED-GNN TEST] {kg.name} s{args.seed} best_ep={best_ep} valid={best_mrr:.4f} | "
        f"c4 MRR={c4['MRR']:.4f} H@1={c4['H@1']:.4f} H@10={c4['H@10']:.4f} MR={c4['MR']:.1f} | "
        f"time={train_time}s vram={peak_vram}MB",
        flush=True,
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rec = {
        "data": kg.name,
        "model": "RED-GNN",
        "dim": args.dim,
        "layers": args.layers,
        "lr": args.lr,
        "reg": args.weight_decay,
        "seed": args.seed,
        "tag": args.tag,
        "best_epoch": best_ep,
        "best_valid_mrr": best_mrr,
        "train_time_s": train_time,
        "peak_vram_mb": peak_vram,
        "trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "test": rows,
    }
    with open(OUT_DIR / f"results_{kg.name}.jsonl", "a") as f:
        f.write(json.dumps(rec) + "\n")

    if args.save_ranks:
        RANKS_DIR.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            RANKS_DIR / f"{kg.name}__REDGNN__s{args.seed}{args.tag}.npz",
            ranks=test_ranks,
        )


if __name__ == "__main__":
    main()
