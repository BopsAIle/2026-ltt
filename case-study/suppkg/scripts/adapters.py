"""Three scorers with one interface: score_tails(h, r) -> np[N], score_heads(r, t) -> np[N],
full_test_ranks() -> np[2E] (head queries then tail queries, filtered, half-ties).

FLPlusAdapter : fuselinker_plus checkpoint runs/suppkg_v1/alt-gate_hybrid_pubmedbert_rich/seed{S}_iter1b600/best.pt
KLaRAdapter   : klar/output/suppkg_v1/KLaR_pubmedbert_E64_K4_seed{S}/best_model.pt
PopAdapter    : pop_rel = #train triples where the candidate fills the queried slot of r
                (logic copied from the earlier evalview/popbase.py so it lives in the repo).
"""
from __future__ import annotations

import os
import sys
from argparse import Namespace

import numpy as np
import torch

from cs_common import ROOT, get_kg

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class PopAdapter:
    name = "pop"

    def __init__(self, seed=None):
        kg = get_kg()
        self.kg = kg
        self.cnt_t = np.zeros((kg.R, kg.N))
        self.cnt_h = np.zeros((kg.R, kg.N))
        np.add.at(self.cnt_t, (kg.train[:, 1], kg.train[:, 2]), 1)
        np.add.at(self.cnt_h, (kg.train[:, 1], kg.train[:, 0]), 1)

    def score_tails(self, h, r):
        return self.cnt_t[r]

    def score_heads(self, r, t):
        return self.cnt_h[r]

    def full_test_ranks(self):
        kg = self.kg
        from cs_common import rank_of

        out = np.empty(2 * len(kg.test))
        E = len(kg.test)
        # vectorised per relation via sorted scores (same as popbase.py)
        for side in (0, 1):
            sorted_cache = {}
            for i, (h, r, t) in enumerate(kg.test.tolist()):
                s = self.cnt_h[r] if side == 0 else self.cnt_t[r]
                key = (side, r)
                if key not in sorted_cache:
                    sorted_cache[key] = np.sort(s)
                ss = sorted_cache[key]
                ans = h if side == 0 else t
                c = s[ans]
                lo, hi = np.searchsorted(ss, c, "left"), np.searchsorted(ss, c, "right")
                gt, eq = kg.N - hi, hi - lo - 1
                kn = set(kg.heads[(r, t)] if side == 0 else kg.tails[(h, r)])
                kn.discard(ans)
                if kn:
                    kv = s[list(kn)]
                    gt -= (kv > c).sum()
                    eq -= (kv == c).sum()
                out[side * E + i] = 1 + gt + eq / 2.0
        return out


class FLPlusAdapter:
    name = "flplus"

    def __init__(self, seed=42, run_dir=None):
        sys.path.insert(0, ROOT)
        os.environ.setdefault("DGLBACKEND", "pytorch")
        from fuselinker_plus import data as fdata
        from fuselinker_plus import evaluate as fevaluate
        from fuselinker_plus.train import EvalContext, build_model, embed_all

        self.fevaluate = fevaluate
        self.run_dir = run_dir or (
            f"{ROOT}/fuselinker_plus/runs/suppkg_v1/alt-gate_hybrid_pubmedbert_rich/seed{seed}_iter1b600"
        )
        ckpt = torch.load(f"{self.run_dir}/best.pt", map_location="cpu", weights_only=False)
        self.ckpt_meta = {k: ckpt[k] for k in ("stage", "iteration", "valid_mrr")}
        args = Namespace(**ckpt["args"])
        self.args = args
        kg = fdata.load_kg("suppkg_v1")
        self.fkg = kg
        gt, _ = fdata.load_graphtext_embedding(kg.data_dir, kg.num_nodes, args.encoder, "full", None, args.embedding_tag)
        nm, _ = fdata.load_name_embedding(kg.data_dir, kg.num_nodes, args.encoder, None, args.embedding_tag)
        model = build_model(args, kg, gt, nm)
        model.remove_auxiliary_heads()
        missing, unexpected = model.load_state_dict(ckpt["state_dict"], strict=False)
        if missing or unexpected:
            raise RuntimeError(f"state_dict mismatch: missing={missing} unexpected={unexpected}")
        model = model.to(DEVICE)
        self.model = model
        need_compact = bool(getattr(args, "full_1vsall", 0))
        self.ctx = EvalContext(
            kg, DEVICE, bool(args.use_ppr), full_graphtext_emb=gt, oof_tables=None,
            need_compact=need_compact, rel_balance_alpha=float(getattr(args, "rel_balance_alpha", 0.5)),
        )
        emb, gamma, beta = embed_all(model, args, self.ctx, DEVICE, kg.num_nodes)
        self.emb = emb.detach()
        self.w = model.relation_weights.detach()
        self.gamma, self.beta = gamma, beta
        # index-space sanity: FL++ loader must equal entity2index.pkl
        ckg = get_kg()
        assert kg.num_nodes == ckg.N and np.array_equal(np.asarray(kg.test_data), ckg.test), "index mismatch"

    @torch.no_grad()
    def score_tails(self, h, r):
        return ((self.emb[h] * self.w[r]) @ self.emb.T).double().cpu().numpy()

    @torch.no_grad()
    def score_heads(self, r, t):
        return ((self.emb[t] * self.w[r]) @ self.emb.T).double().cpu().numpy()

    def full_test_ranks(self):
        kg = self.fkg
        return self.fevaluate.full_ranks(
            self.emb, self.w, kg.test_data, kg.total_data, int(getattr(self.args, "eval_batch_size", 1024)),
            known=self.ctx.known,
        )

    def diag(self):
        d = {}
        if self.gamma is not None:
            d.update(self.fevaluate.gamma_by_degree(self.gamma, self.fkg.train_degree))
        if self.beta is not None:
            d.update(self.fevaluate.beta_by_degree(self.beta, self.fkg.train_degree))
        return d


class KLaRAdapter:
    name = "klar"

    def __init__(self, seed=42, encoder="pubmedbert"):
        base = f"{ROOT}/klar"
        sys.path.insert(0, base)
        from klar.model.klar_net import KLaRLightningModule

        pro = f"{base}/data/suppkg_v1/pro_data"
        self.train_pt = torch.load(f"{pro}/train_triples.pt")
        self.test_pt = torch.load(f"{pro}/test_triples.pt")
        all_true = torch.load(f"{pro}/all_true_triples.pt")
        n_ent = sum(1 for l in open(f"{pro}/entity2id.txt") if l.strip())
        n_rel = sum(1 for l in open(f"{pro}/relation2id.txt") if l.strip())
        text_emb = torch.load(f"{pro}/text_emb_{encoder}.pt")
        model = KLaRLightningModule(
            num_entities=n_ent, num_relations=n_rel, text_embeddings=text_emb,
            train_triples=self.train_pt, all_true_triples=all_true,
        ).to(DEVICE)
        sd = torch.load(f"{base}/output/suppkg_v1/KLaR_{encoder}_E64_K4_seed{seed}/best_model.pt", map_location=DEVICE)
        # The checkpoints were saved by an older klar_net whose graph buffers are NOT sorted by relation;
        # the current code pre-sorts edges and builds rel_slices over that order. The graph is the same
        # (train triples + inverses), so keep the freshly built graph buffers and load only learned weights.
        graph_bufs = ("edge_src", "edge_dst", "edge_rel", "segment_ids")
        assert sd["edge_src"].numel() == model.edge_src.numel()
        assert torch.equal(torch.sort(sd["edge_rel"].cpu())[0], model.edge_rel.cpu())
        for k in graph_bufs:
            sd[k] = getattr(model, k)
        model.load_state_dict(sd)
        model.eval()
        self.model = model
        with torch.no_grad():
            self.z_all, _, _ = model.compute_entity_representations()
        ckg = get_kg()
        assert n_ent == ckg.N and np.array_equal(self.test_pt.numpy(), ckg.test), "index mismatch"

    @torch.no_grad()
    def score_tails(self, h, r):
        d = self.model.decoder
        return d.score_all_tails(self.z_all, torch.tensor([h], device=DEVICE), torch.tensor([r], device=DEVICE))[0].double().cpu().numpy()

    @torch.no_grad()
    def score_heads(self, r, t):
        d = self.model.decoder
        return d.score_all_heads(self.z_all, torch.tensor([r], device=DEVICE), torch.tensor([t], device=DEVICE))[0].double().cpu().numpy()

    @torch.no_grad()
    def full_test_ranks(self):
        out = []
        for start in range(0, len(self.test_pt), 1024):
            b = self.test_pt[start : start + 1024].to(DEVICE)
            out.extend(self.model._evaluate_filtered_batch(b, self.z_all))
        inter = np.asarray(out, dtype=np.float64).reshape(-1, 2)   # [:,0]=tail rank, [:,1]=head rank
        return np.concatenate([inter[:, 1], inter[:, 0]])           # head queries first, then tail


def make(model, seed=42):
    return {"flplus": FLPlusAdapter, "klar": KLaRAdapter, "pop": PopAdapter}[model](seed)
