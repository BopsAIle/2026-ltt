"""Task 3 - evaluation: 2 protocols x 4 slices x degree groups, in one call.

Query order everywhere = myutils order: first all head queries (replace s), then all
tail queries (replace o). The "node to predict" of a head query is s, of a tail query o.

protocols
  sampled : myutils.perturb_and_get_filtered_rank (FuseLinker protocol, neg_sample_size_eval
            candidates drawn from the nodes of the evaluated set, filtered). random is reseeded
            with `seed` so the result equals myutils.calc_mrr called after random.seed(seed).
  full    : filtered ranking against all N nodes; every known triple of train/valid/test other
            than the answer is removed. Ties are counted as half (realistic rank).
slices (entity based, V_train = nodes with >= 1 train triple)
  c1_train_seen  : h, t in V_train          c2_one_seen : exactly one of h, t in V_train
  c3_both_unseen : h, t not in V_train      c4_overall  : all
"""
from __future__ import annotations

import random
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F

from fuselinker_plus import data as fdata
from fuselinker_plus.fl_common import myutils
from fuselinker_plus.model import info_nce

SLICES = ("c1_train_seen", "c2_one_seen", "c3_both_unseen", "c4_overall")
DEGREE_GROUPS = (("le2", 0, 2), ("3_10", 3, 10), ("gt10", 11, None))
HITS = (1, 3, 10)


def degree_group_masks(deg):
    deg = np.asarray(deg)
    out = {}
    for name, lo, hi in DEGREE_GROUPS:
        m = deg >= lo
        if hi is not None:
            m &= deg <= hi
        out[name] = m
    return out


def slice_masks(triples, train_nodes):
    seen_h, seen_t = train_nodes[triples[:, 0]], train_nodes[triples[:, 2]]
    n_seen = seen_h.astype(int) + seen_t.astype(int)
    masks = {
        "c1_train_seen": n_seen == 2,
        "c2_one_seen": n_seen == 1,
        "c3_both_unseen": n_seen == 0,
        "c4_overall": np.ones(len(triples), bool),
    }
    assert (
        masks["c1_train_seen"].sum()
        + masks["c2_one_seen"].sum()
        + masks["c3_both_unseen"].sum()
        == len(triples)
    )
    return masks


# ---------------------------------------------------------------- ranks
def sampled_ranks(emb, w, triples, total_data, neg_sample_size_eval=100, seed=0, known=None):
    """1-indexed ranks [2E] (head queries then tail queries), matching myutils.calc_mrr."""
    triples = np.asarray(triples, dtype=np.int64)
    E = len(triples)
    if E == 0:
        return np.empty(0, dtype=np.float64)
    if E <= 25_000 and len(total_data) <= 500_000:
        random.seed(seed)
        with torch.no_grad():
            t = torch.as_tensor(triples, dtype=torch.long, device=emb.device)
            s, r, o = t[:, 0], t[:, 1], t[:, 2]
            f_key = (id(total_data), len(total_data))
            to_filter = _FILTER_SET_CACHE.get(f_key)
            if to_filter is None:
                to_filter = {tuple(x) for x in np.asarray(total_data).tolist()}
                _FILTER_SET_CACHE[f_key] = to_filter
            ranks_s = myutils.perturb_and_get_filtered_rank(
                emb, w, s, r, o, len(s), to_filter, neg_sample_size_eval, filter_o=False
            )
            ranks_o = myutils.perturb_and_get_filtered_rank(
                emb, w, s, r, o, len(s), to_filter, neg_sample_size_eval
            )
        return (torch.cat([ranks_s, ranks_o]) + 1).double().cpu().numpy()

    # Fast GPU vectorized filtered sampled ranking for large graphs (e.g. PrimeKG 405k test triples)
    rng = np.random.default_rng(seed)
    uniq_nodes = np.unique(triples[:, [0, 2]])
    out = np.empty(2 * E, dtype=np.float64)
    batch_size = 4096
    with torch.no_grad():
        for side in (0, 1):  # 0: replace head, 1: replace tail
            for start in range(0, E, batch_size):
                b = triples[start : start + batch_size]
                B = len(b)
                bt = torch.as_tensor(b, dtype=torch.long, device=emb.device)
                cands_np = uniq_nodes[rng.integers(0, len(uniq_nodes), size=(B, neg_sample_size_eval))]
                cands_t = torch.as_tensor(cands_np, dtype=torch.long, device=emb.device)
                if side == 0:
                    q = (emb[bt[:, 2]] * w[bt[:, 1]]).unsqueeze(1)       # [B, 1, D]
                    ans = bt[:, 0]
                else:
                    q = (emb[bt[:, 0]] * w[bt[:, 1]]).unsqueeze(1)       # [B, 1, D]
                    ans = bt[:, 2]
                target_score = (q.squeeze(1) * emb[ans]).sum(-1, keepdim=True)  # [B, 1]
                cand_emb = emb[cands_t]                                         # [B, K, D]
                cand_scores = (q * cand_emb).sum(-1)                            # [B, K]
                cand_scores = cand_scores.masked_fill(cands_t == ans.unsqueeze(1), float("-inf"))
                ranks = 1.0 + (cand_scores > target_score).sum(1).double()
                out[side * E + start : side * E + start + B] = ranks.cpu().numpy()
    return out


_FILTER_SET_CACHE = {}
_FULL_RANK_MASK_CACHE = {}


def _known_index(total_data):
    tails, heads = defaultdict(set), defaultdict(set)
    for h, r, t in np.asarray(total_data).tolist():
        tails[(h, r)].add(t)
        heads[(r, t)].add(h)
    tails = {k: list(v) for k, v in tails.items()}
    heads = {k: list(v) for k, v in heads.items()}
    return tails, heads


def full_ranks(emb, w, triples, total_data, batch_size=256, known=None):
    """1-indexed filtered ranks [2E] over all nodes (head queries then tail queries)."""
    tails, heads = known if known is not None else _known_index(total_data)
    triples = np.asarray(triples)
    E = len(triples)
    if E == 0:
        return np.empty(0, dtype=np.float64)
    cache_prefix = (
        (id(known), E, batch_size, int(triples[0, 0]), int(triples[-1, 2]))
        if known is not None and E >= 1000
        else None
    )
    out = np.empty(2 * E, dtype=np.float64)
    with torch.no_grad():
        for side in (0, 1):                     # 0: replace head, 1: replace tail
            for start in range(0, E, batch_size):
                b = triples[start : start + batch_size]
                bt = torch.as_tensor(b, dtype=torch.long, device=emb.device)
                if side == 0:
                    query = emb[bt[:, 2]] * w[bt[:, 1]]
                    answer = bt[:, 0]
                else:
                    query = emb[bt[:, 0]] * w[bt[:, 1]]
                    answer = bt[:, 2]
                scores = query @ emb.t()                                   # [B, N]
                target = scores.gather(1, answer.view(-1, 1)).clone()
                ckey = (*cache_prefix, side, start) if cache_prefix is not None else None
                if ckey is not None and ckey in _FULL_RANK_MASK_CACHE:
                    rc_pair = _FULL_RANK_MASK_CACHE[ckey]
                else:
                    rows, cols = [], []
                    for i, (h, r, t) in enumerate(b.tolist()):
                        known_list = heads.get((r, t), ()) if side == 0 else tails.get((h, r), ())
                        n_k = len(known_list)
                        if n_k > 1:
                            rows.extend([i] * n_k)
                            cols.extend(known_list)
                        elif n_k == 1:
                            ans = h if side == 0 else t
                            if known_list[0] != ans:
                                rows.append(i)
                                cols.append(known_list[0])
                    if rows:
                        rc_pair = (
                            torch.tensor(rows, dtype=torch.long),
                            torch.tensor(cols, dtype=torch.long),
                        )
                    else:
                        rc_pair = None
                    if ckey is not None:
                        _FULL_RANK_MASK_CACHE[ckey] = rc_pair
                if rc_pair is not None:
                    scores[
                        rc_pair[0].to(emb.device, non_blocking=True),
                        rc_pair[1].to(emb.device, non_blocking=True),
                    ] = float("-inf")
                    scores.scatter_(1, answer.view(-1, 1), target)
                greater = (scores > target).sum(1).double()
                equal = (scores == target).sum(1).double() - 1.0            # minus itself
                out[side * E + start : side * E + start + len(b)] = (
                    (1.0 + greater + 0.5 * equal).cpu().numpy()
                )
    return out


# ---------------------------------------------------------------- metrics
def rank_metrics(ranks):
    n = len(ranks)
    if n == 0:
        return {"MR": float("nan"), "MRR": float("nan"), **{f"H@{k}": float("nan") for k in HITS}}
    ranks = np.asarray(ranks, dtype=np.float64)
    return {
        "MR": float(ranks.mean()),
        "MRR": float((1.0 / ranks).mean()),
        **{f"H@{k}": float((ranks <= k).mean()) for k in HITS},
    }


def metrics_for(ranks, query_mask, answer_deg):
    """Overall metrics + MRR/H@1 per degree group of the node to predict."""
    r = ranks[query_mask]
    row = rank_metrics(r)
    groups = degree_group_masks(answer_deg[query_mask])
    for g, m in groups.items():
        gm = rank_metrics(r[m])
        row[f"MRR_deg_{g}"] = gm["MRR"]
        row[f"H1_deg_{g}"] = gm["H@1"]
        row[f"H@1_deg_{g}"] = gm["H@1"]
        row[f"nq_deg_{g}"] = int(m.sum())
    # Backwards-compatible aliases for '3to10'
    row["MRR_deg_3to10"] = row["MRR_deg_3_10"]
    row["H1_deg_3to10"] = row["H1_deg_3_10"]
    row["H@1_deg_3to10"] = row["H@1_deg_3_10"]
    row["nq_deg_3to10"] = row["nq_deg_3_10"]
    return row


def evaluate(
    emb,
    w,
    triples,
    total_data,
    train_degree,
    protocols=("sampled", "full"),
    neg_sample_size_eval=100,
    seed=0,
    batch_size=256,
    known=None,
):
    """-> list of dict rows: protocol, slice, n_edges, n_queries, MR, MRR, H@k, degree metrics."""
    triples = np.asarray(triples)
    train_degree = np.asarray(train_degree)
    train_nodes = train_degree > 0
    masks = slice_masks(triples, train_nodes)
    answer_deg = np.concatenate([train_degree[triples[:, 0]], train_degree[triples[:, 2]]])
    rows = []
    for protocol in protocols:
        if protocol == "sampled":
            ranks = sampled_ranks(emb, w, triples, total_data, neg_sample_size_eval, seed, known=known)
        elif protocol == "full":
            ranks = full_ranks(emb, w, triples, total_data, batch_size, known)
        else:
            raise ValueError(protocol)
        for name in SLICES:
            m = masks[name]
            qm = np.concatenate([m, m])
            row = {
                "protocol": protocol,
                "slice": name,
                "n_edges": int(m.sum()),
                "n_queries": int(qm.sum()),
            }
            row.update(metrics_for(ranks, qm, answer_deg))
            rows.append(row)
    return rows


# ---------------------------------------------------------------- stage 1a/1b valid & diagnostics
@torch.no_grad()
def valid_cl_loss(model, valid_nodes, batch_size=512, device="cpu"):
    """Evaluate symmetric InfoNCE L_CL on valid nodes (Stage 1A checkpoint criterion)."""
    was_training = model.training
    model.eval()
    nodes = np.asarray(valid_nodes, dtype=np.int64)
    losses, weights = [], []
    temp = float(getattr(model.args, "cl_temperature", 0.1))
    for start in range(0, len(nodes), batch_size):
        chunk = torch.as_tensor(nodes[start : start + batch_size], dtype=torch.long, device=device)
        if len(chunk) < 2:
            continue
        enc = model.encode_projectors(chunk)
        losses.append(float(info_nce(enc["g_unit"], enc["t_unit"], temp)))
        weights.append(len(chunk))
    if was_training:
        model.train()
    return float(np.average(losses, weights=weights)) if losses else float("nan")


@torch.no_grad()
def valid_mask_loss(model, h_eval, valid_data, num_rels, mask_neg_ratio=1.0, seed=0):
    """Evaluate L_mask on valid edges using node embeddings h_eval from the train graph (Stage 1B)."""
    rng = np.random.RandomState(seed)
    valid_data = np.asarray(valid_data, dtype=np.int64)
    uniq_v, inv = np.unique(valid_data[:, [0, 2]], return_inverse=True)
    edges_l = np.stack([inv[: len(valid_data)], valid_data[:, 1], inv[len(valid_data) :]], axis=1)
    n_neg = int(round(len(edges_l) * mask_neg_ratio))
    neg_l = fdata.sample_mask_negatives(len(uniq_v), edges_l[:, [0, 2]], n_neg, rng=rng)
    neg_g = np.stack([uniq_v[neg_l[:, 0]], uniq_v[neg_l[:, 1]]], axis=1) if len(neg_l) else np.zeros((0, 2), dtype=np.int64)

    mask_pairs = torch.as_tensor(
        np.concatenate([valid_data[:, [0, 2]], neg_g], axis=0),
        dtype=torch.long,
        device=h_eval.device,
    )
    mask_labels = torch.as_tensor(
        np.concatenate([valid_data[:, 1], np.full(len(neg_g), num_rels)], axis=0),
        dtype=torch.long,
        device=h_eval.device,
    )
    return float(model.mask_loss(h_eval, mask_pairs, mask_labels))


def dm_loss_same_way(emb, w, triples, num_nodes, negative_rate=20, seed=0, max_triples=20000):
    """BCE (no L2) of DistMult on `triples` with negatives corrupting h/t uniformly over all nodes.

    Used identically on train and valid triples at the best checkpoint (leak diagnostic)."""
    rng = np.random.RandomState(seed)
    triples = np.asarray(triples)
    if len(triples) > max_triples:
        triples = triples[rng.choice(len(triples), max_triples, replace=False)]
    neg = np.tile(triples, (negative_rate, 1))
    values = rng.randint(num_nodes, size=len(neg))
    sub = rng.uniform(size=len(neg)) > 0.5
    neg[sub, 0] = values[sub]
    neg[~sub, 2] = values[~sub]
    samples = torch.as_tensor(
        np.concatenate([triples, neg]), dtype=torch.long, device=emb.device
    )
    labels = torch.zeros(len(samples), device=emb.device)
    labels[: len(triples)] = 1.0
    with torch.no_grad():
        score = torch.sum(emb[samples[:, 0]] * w[samples[:, 1]] * emb[samples[:, 2]], dim=1)
        return float(F.binary_cross_entropy_with_logits(score, labels))


def gamma_by_degree(gamma, train_degree):
    """Mean gamma (over nodes and dims) overall and per train-degree group."""
    g = (
        gamma.mean(dim=-1).detach().cpu().numpy()
        if torch.is_tensor(gamma)
        else np.asarray(gamma)
    )
    out = {"gamma_all": float(g.mean())}
    for name, m in degree_group_masks(train_degree).items():
        out[f"gamma_deg_{name}"] = float(g[m].mean()) if m.any() else float("nan")
    out["gamma_deg_3to10"] = out["gamma_deg_3_10"]
    return out


def beta_by_degree(beta, train_degree):
    """Mean beta (over nodes and dims) overall and per train-degree group."""
    if beta is None:
        return {}
    b = (
        beta.mean(dim=-1).detach().cpu().numpy()
        if torch.is_tensor(beta)
        else np.asarray(beta)
    )
    out = {"beta_all": float(b.mean())}
    for name, m in degree_group_masks(train_degree).items():
        out[f"beta_deg_{name}"] = float(b[m].mean()) if m.any() else float("nan")
    out["beta_deg_3to10"] = out["beta_deg_3_10"]
    return out
