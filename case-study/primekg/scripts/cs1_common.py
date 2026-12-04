"""Shared helpers for case study #1 (PrimeKG cold-start).

Index space = fuselinker_plus.data.load_kg('primekg') (identical to KLaR pro_data/entity2id.txt; asserted).

Query convention used everywhere in this folder
  a query row is (q, r, ans, side)
    side 0 = head query (?, r, t): q = t, ans = h, filter = heads[(r, t)]
    side 1 = tail query (h, r, ?): q = h, ans = t, filter = tails[(h, r)]
Rank convention = fuselinker_plus.evaluate.full_ranks: filtered against train+valid+test,
rank = 1 + #greater + 0.5 * #equal.
Type-constrained protocol: candidates restricted to node types that ever fill slot (r, side) in train
(the answer itself is always kept).
"""
from __future__ import annotations

import json
import os
import sys
from argparse import Namespace
from functools import lru_cache

import numpy as np
import torch

ROOT = "/home/anhlq/Documents/2026-ltt"
CS = f"{ROOT}/case-study/primekg"
CACHE, RANKS, OUT = f"{CS}/cache", f"{CS}/ranks", f"{CS}/out"
for d in (CACHE, RANKS, OUT):
    os.makedirs(d, exist_ok=True)
sys.path.insert(0, ROOT)
os.environ.setdefault("DGLBACKEND", "pytorch")

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ENCODERS = ("pubmedbert", "bert", "flant5")
FLPP_RUN = ROOT + "/fuselinker_plus/runs/primekg/best_{enc}_rich/seed42_iter1b600"
KLAR_DIR = ROOT + "/klar"
KLAR_CKPT = KLAR_DIR + "/output/primekg/KLaR_{enc}_E64_K4_seed42/best_model.pt"

ONTOLOGY_RELS = {
    "anatomy_anatomy", "molfunc_molfunc", "bioprocess_bioprocess", "phenotype_phenotype",
    "cellcomp_cellcomp", "pathway_pathway", "disease_disease", "exposure_exposure",
}
BIODRUG_RELS = {
    "drug_protein", "indication", "contraindication", "off-label use", "disease_protein", "drug_drug",
}


# ---------------------------------------------------------------- data
@lru_cache(maxsize=1)
def get_kg():
    from fuselinker_plus import data as fdata
    from fuselinker_plus import evaluate as fev

    kg = fdata.load_kg("primekg")
    kg.known = fev._known_index(kg.total_data)
    i2e = kg.kg.index2entity
    kg.ent = [str(i2e[i]) for i in range(kg.num_nodes)]
    kg.rel_names = [kg.kg.index2relation[i][1] for i in range(kg.num_rels)]
    names = json.load(open(f"{kg.data_dir}/fp_names_rich.json"))
    kg.names = [names[e]["name"] for e in kg.ent]
    kg.types = [names[e]["type"] for e in kg.ent]
    kg.type_list = sorted(set(kg.types))
    kg.type_id = np.array([kg.type_list.index(t) for t in kg.types])
    kg.seen = kg.train_degree > 0
    kg.test_sub_idx = np.random.RandomState(42).choice(len(kg.test_data), 50_000, replace=False)
    return kg


def rel_family(rname):
    if rname in ONTOLOGY_RELS:
        return "ontology"
    if rname in BIODRUG_RELS:
        return "bio-drug"
    return "other"


@lru_cache(maxsize=1)
def allowed_type_masks():
    """{(r, side): bool tensor [N] on DEV}: node types that fill slot (r, side) of some train triple."""
    kg = get_kg()
    tr = kg.train_data
    T = len(kg.type_list)
    out = {}
    for side, col in ((0, 0), (1, 2)):
        pres = np.zeros((kg.num_rels, T), bool)
        pres[tr[:, 1], kg.type_id[tr[:, col]]] = True
        for r in range(kg.num_rels):
            out[(r, side)] = torch.from_numpy(pres[r][kg.type_id]).to(DEV)
    return out


def make_queries(triples):
    """[2E, 4] (q, r, ans, side): first all head queries, then all tail queries (= full_ranks order)."""
    t = np.asarray(triples, dtype=np.int64)
    head_q = np.stack([t[:, 2], t[:, 1], t[:, 0], np.zeros(len(t), np.int64)], 1)
    tail_q = np.stack([t[:, 0], t[:, 1], t[:, 2], np.ones(len(t), np.int64)], 1)
    return np.concatenate([head_q, tail_q])


def known_list(kg, q, r, ans, side):
    if side == 0:
        return kg.known[1].get((r, q), ())
    return kg.known[0].get((q, r), ())


# ---------------------------------------------------------------- generic ranker
@torch.no_grad()
def rank_queries(score_fn, queries, batch=512, want_topk=0, topk_queries=None):
    """score_fn(q[B], r[B], side:int) -> torch [B, N] on DEV.
    Returns full_rank[Q], tc_rank[Q] (float64) and, if want_topk, {query_idx: (full_topk, tc_topk)}
    for query indices in topk_queries (top-k after removing known positives other than the answer;
    the answer itself stays in the list)."""
    kg = get_kg()
    masks = allowed_type_masks()
    Q = len(queries)
    full = np.empty(Q)
    tc = np.empty(Q)
    tops = {}
    want = set(topk_queries) if topk_queries is not None else set()
    for side in (0, 1):
        idx_side = np.where(queries[:, 3] == side)[0]
        for s in range(0, len(idx_side), batch):
            ii = idx_side[s : s + batch]
            qb = queries[ii]
            q_t = torch.as_tensor(qb[:, 0], device=DEV)
            r_t = torch.as_tensor(qb[:, 1], device=DEV)
            a_t = torch.as_tensor(qb[:, 2], device=DEV)
            sc = score_fn(q_t, r_t, side).double()
            target = sc.gather(1, a_t.view(-1, 1)).clone()
            rows, cols = [], []
            for j, (q, r, a, _) in enumerate(qb.tolist()):
                kl = known_list(kg, q, r, a, side)
                if kl:
                    rows.extend([j] * len(kl))
                    cols.extend(kl)
            if rows:
                sc[torch.tensor(rows, device=DEV), torch.tensor(cols, device=DEV)] = float("-inf")
            sc.scatter_(1, a_t.view(-1, 1), target)
            g = (sc > target).sum(1).double()
            e = (sc == target).sum(1).double() - 1
            full[ii] = (1 + g + 0.5 * e).cpu().numpy()
            if want_topk:
                sel = [j for j, qi in enumerate(ii) if qi in want]
                for j in sel:
                    tops.setdefault(int(ii[j]), [None, None])[0] = torch.topk(sc[j], want_topk).indices.cpu().numpy()
            tmask = torch.stack([masks[(int(r), side)] for r in qb[:, 1]])
            tmask.scatter_(1, a_t.view(-1, 1), True)
            sc.masked_fill_(~tmask, float("-inf"))
            g = (sc > target).sum(1).double()
            e = (sc == target).sum(1).double() - 1
            tc[ii] = (1 + g + 0.5 * e).cpu().numpy()
            if want_topk:
                for j in sel:
                    tops[int(ii[j])][1] = torch.topk(sc[j], want_topk).indices.cpu().numpy()
    return (full, tc, tops) if want_topk else (full, tc)


# ---------------------------------------------------------------- FL++
def load_flpp(enc, run_dir=None):
    """(emb [N,d] on DEV, w [R,d] on DEV, ckpt meta). Cached in cache/flpp_<enc>.pt."""
    cpath = f"{CACHE}/flpp_{enc}.pt" if run_dir is None else None
    if cpath and os.path.exists(cpath):
        c = torch.load(cpath)
        return c["emb"].to(DEV), c["w"].to(DEV), c["meta"]
    from fuselinker_plus import data as fdata
    from fuselinker_plus import train as ftrain

    run_dir = run_dir or FLPP_RUN.format(enc=enc)
    ckpt = torch.load(f"{run_dir}/best.pt", map_location="cpu", weights_only=False)
    args = Namespace(**ckpt["args"])
    kg = get_kg()
    gt, _ = fdata.load_graphtext_embedding(kg.data_dir, kg.num_nodes, args.encoder, "full", None, args.embedding_tag)
    nm, _ = fdata.load_name_embedding(kg.data_dir, kg.num_nodes, args.encoder, None, args.embedding_tag)
    model = ftrain.build_model(args, kg, gt, nm)
    if args.model != "original" and hasattr(model, "remove_auxiliary_heads"):
        model.remove_auxiliary_heads()
    missing, unexpected = model.load_state_dict(ckpt["state_dict"], strict=False)
    if missing or unexpected:
        raise RuntimeError(f"state_dict mismatch: missing={missing} unexpected={unexpected}")
    model = model.to(DEV)
    need_compact = args.model != "original" and bool(getattr(args, "full_1vsall", 0))
    need_ppr = args.model != "original" and bool(args.use_ppr)
    ctx = ftrain.EvalContext(
        kg, DEV, need_ppr, full_graphtext_emb=gt, oof_tables=None, need_compact=need_compact,
        rel_balance_alpha=float(getattr(args, "rel_balance_alpha", 0.5)),
    )
    emb, gamma, beta = ftrain.embed_all(model, args, ctx, DEV, kg.num_nodes)
    w = model.relation_weights.detach()
    meta = {k: ckpt[k] for k in ("stage", "iteration", "valid_mrr")}
    if gamma is not None:
        g = gamma.mean(1).cpu().numpy() if gamma.dim() > 1 else gamma.cpu().numpy()
        meta["gamma_unseen_mean"] = float(g[~kg.seen].mean()) if (~kg.seen).any() else None
        meta["gamma_seen_mean"] = float(g[kg.seen].mean())
    emb = emb.detach()
    if cpath:
        torch.save({"emb": emb.cpu(), "w": w.cpu(), "meta": meta}, cpath)
    del model, ctx
    torch.cuda.empty_cache()
    return emb, w, meta


def distmult_score_fn(emb, w):
    def f(q, r, side):
        return (emb[q] * w[r]) @ emb.T
    return f


# ---------------------------------------------------------------- KLaR
class KLaR:
    def __init__(self, enc):
        sys.path.insert(0, KLAR_DIR)
        from klar.model.klar_net import KLaRLightningModule

        kg = get_kg()
        pro = f"{KLAR_DIR}/data/primekg/pro_data"
        ents = [l.rstrip("\n") for l in open(f"{pro}/entity2id.txt") if l.strip()]
        assert ents == kg.ent, "KLaR entity order differs from FL++"
        train_pt = torch.load(f"{pro}/train_triples.pt")
        assert np.array_equal(train_pt.numpy(), kg.train_data), "KLaR train triples differ"
        text_emb = torch.load(f"{pro}/text_emb_{enc}.pt")
        self.text_emb = text_emb
        model = KLaRLightningModule(
            num_entities=kg.num_nodes, num_relations=kg.num_rels, text_embeddings=text_emb,
            train_triples=train_pt, all_true_triples=torch.from_numpy(kg.total_data).long(),
            d_s=256, d=256, num_rgnn_layers=2, num_experts=64, top_k=4, num_negatives=128,
            lr=2e-3, weight_decay=1e-4, dropout=0.1,
        ).to(DEV)
        sd = torch.load(KLAR_CKPT.format(enc=enc), map_location=DEV)
        self.buffer_fix = False
        for k in ("edge_src", "edge_dst", "edge_rel", "segment_ids"):
            if not torch.equal(sd[k], getattr(model, k)):
                self.buffer_fix = True
        if self.buffer_fix:  # older ckpt: graph buffers not sorted by relation (see case study #2)
            assert torch.equal(torch.sort(sd["edge_rel"])[0], model.edge_rel)
            for k in ("edge_src", "edge_dst", "edge_rel", "segment_ids"):
                sd[k] = getattr(model, k)
        model.load_state_dict(sd)
        model.eval()
        self.model = model
        with torch.no_grad():
            self.z_all, _, _ = model.compute_entity_representations()
        self.z_orig = self.z_all.clone()

    def score_fn(self):
        d = self.model.decoder

        def f(q, r, side):
            if side == 1:
                return d.score_all_tails(self.z_all, q, r)
            return d.score_all_heads(self.z_all, r, q)
        return f

    def score_fn_query_side(self, z_query):
        """Query node uses z_query (e.g. NN-substituted), candidates keep the trained z_orig."""
        d = self.model.decoder
        zq = d.in_norm(z_query)
        zc = d.in_norm(self.z_orig)

        def f(q, r, side):
            if side == 1:
                hr, _, _ = d.EffectiveRelation(zq[q], r)
                return hr @ zc.T
            z_t = zq[q]
            V = zc.size(0)
            out = torch.empty((len(q), V), dtype=zc.dtype, device=zc.device)
            for rr in torch.unique(r):
                msk = r == rr
                r_vec = d.router_rel_emb.weight[rr.item()].unsqueeze(0).expand(V, -1)
                logits = d.router_mlp(torch.cat([zc, r_vec], dim=-1))
                tl, ti = torch.topk(logits, d.top_k, dim=-1)
                pi = torch.softmax(tl, dim=-1)
                rel = (pi.unsqueeze(-1) * d.expert_rel_emb[:, rr.item(), :][ti]).sum(1)
                out[msk] = z_t[msk] @ d.out_norm(zc * rel).T
            return out
        return f

    def apply_nn_text(self, name_emb):
        """z_all[u] := z_all[s] for every unseen u, s = most name-similar seen node of the same type."""
        nn_map = nn_seen_same_type(name_emb)
        z = self.z_orig.clone()
        u = torch.as_tensor(list(nn_map.keys()), device=DEV)
        s = torch.as_tensor(list(nn_map.values()), device=DEV)
        z[u] = self.z_orig[s]
        self.z_all = z
        return nn_map

    def reset(self):
        self.z_all = self.z_orig.clone()


# ---------------------------------------------------------------- text helpers
def load_name_rich(enc):
    from fuselinker_plus import data as fdata

    kg = get_kg()
    nm, _ = fdata.load_name_embedding(kg.data_dir, kg.num_nodes, enc, None, "rich")
    x = torch.as_tensor(np.asarray(nm), dtype=torch.float32, device=DEV)
    return torch.nn.functional.normalize(x, dim=1)


@torch.no_grad()
def nn_seen_same_type(name_unit, k=1):
    """{unseen u: nearest seen node of the same type by cosine of name_rich} (k=1) or lists (k>1)."""
    kg = get_kg()
    out = {}
    seen = torch.as_tensor(kg.seen, device=DEV)
    tid = torch.as_tensor(kg.type_id, device=DEV)
    unseen = np.where(~kg.seen)[0]
    for s in range(0, len(unseen), 1024):
        u = torch.as_tensor(unseen[s : s + 1024], device=DEV)
        sim = name_unit[u] @ name_unit.T
        ok = seen.unsqueeze(0) & (tid.unsqueeze(0) == tid[u].unsqueeze(1))
        sim.masked_fill_(~ok, float("-inf"))
        top = torch.topk(sim, k, dim=1).indices.cpu().numpy()
        for a, b in zip(u.cpu().numpy(), top):
            out[int(a)] = int(b[0]) if k == 1 else [int(x) for x in b]
    return out


def text_score_fn(name_unit):
    def f(q, r, side):
        return name_unit[q] @ name_unit.T
    return f


def pop_score_fn():
    kg = get_kg()
    tr = kg.train_data
    cnt = np.zeros((2, kg.num_rels, kg.num_nodes), np.float32)
    np.add.at(cnt[0], (tr[:, 1], tr[:, 0]), 1)   # side 0: answer is the head
    np.add.at(cnt[1], (tr[:, 1], tr[:, 2]), 1)   # side 1: answer is the tail
    cnt_t = torch.as_tensor(cnt, device=DEV)

    def f(q, r, side):
        return cnt_t[side][r]
    return f


# ---------------------------------------------------------------- metrics
def mrr(r):
    r = np.asarray(r, dtype=np.float64)
    return float(np.mean(1.0 / r)) if len(r) else float("nan")


def hits(r, k):
    r = np.asarray(r, dtype=np.float64)
    return float(np.mean(r <= k)) if len(r) else float("nan")
