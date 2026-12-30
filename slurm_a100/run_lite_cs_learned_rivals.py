#!/usr/bin/env python3
"""P3.4 Case Study Evaluator: Learned-model rivals (PrismLink-Lite, PrismLink, FL-MoE, RGCN, ComplEx)
on PrismLink-Lite Case Study 1 (DRUG_TARGET_GENE) & Case Study 2 (DISEASE_GENE)
under the identical slot-constrained filtered protocol of `case-study/lite_cs/scripts/confirm.py`.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from argparse import Namespace
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
CS_SCRIPTS = ROOT / "case-study" / "lite_cs" / "scripts"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(CS_SCRIPTS))
sys.path.insert(0, str(ROOT / "fuselinker_moe" / "case_studies"))

import common as C  # noqa: E402
from baselines_kge.kge_models import MODELS  # noqa: E402
from baselines_kge.run_kge import FilterIndex, default_schedule, full_ranks  # noqa: E402
from moe_scorer import MoEScorer  # noqa: E402


def score_metrics(ranks: np.ndarray) -> dict:
    return {
        "MRR": float((1.0 / ranks).mean()),
        "H@1": float((ranks <= 1).mean()),
        "H@3": float((ranks <= 3).mean()),
        "H@10": float((ranks <= 10).mean()),
        "MR": float(ranks.mean()),
    }


def make_moe_scorer(kv: C.KGView, ckpt_path: Path):
    ms = MoEScorer(ckpt_path, kv.kg, device=C.DEV)

    @torch.no_grad()
    def _fn(q: np.ndarray, r_id: int, side: int) -> np.ndarray:
        R = ms.R
        q_t = torch.as_tensor(q, dtype=torch.long, device=C.DEV)
        qr_t = torch.full_like(q_t, r_id + R if side == 0 else r_id)
        sc = ms.model.score_all(q_t, qr_t, ctx=ms.ctx)
        return sc.float().cpu().numpy()

    return _fn


def make_v2_scorer(kv: C.KGView, ckpt_path: Path):
    from fuselinker_plus import data as fdata
    from fuselinker_v2.model import CompactRelationGraphV2, FuseLinkerV2
    from fuselinker_v2.structural import StructuralPairwiseEngine

    c = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    a = Namespace(**c["args"])
    blend = float(c["summary"]["pairwise_blend"])
    kg = kv.kg
    tr = np.asarray(kg.train_data, dtype=np.int64)
    gt, _ = fdata.load_graphtext_embedding(kg.data_dir, kg.num_nodes, encoder=a.encoder, version="full", embedding_tag=a.embedding_tag)
    ne, _ = fdata.load_name_embedding(kg.data_dir, kg.num_nodes, encoder=a.encoder, embedding_tag=a.embedding_tag)
    cg = CompactRelationGraphV2(kg.num_nodes, kg.num_rels, tr, device=C.DEV, rel_balance_alpha=0.5)
    se = StructuralPairwiseEngine(kg.num_nodes, kg.num_rels, tr, ne, device=C.DEV, knn_k=a.knn_k, ppr_alpha=a.ppr_alpha)
    m = FuseLinkerV2(
        num_nodes=kg.num_nodes, num_rels=kg.num_rels, graphtext_embeddings=gt, name_embeddings=ne,
        train_degree=np.asarray(kg.train_degree, dtype=np.int64), compact_graph=cg, struct_engine=se,
        dim=a.dim, inter_dim=a.inter_dim, rgcn_layers=a.rgcn_layers, num_bases=a.num_bases,
        dropout=a.dropout, ppr_alpha=a.ppr_alpha, ppr_k=a.ppr_k, input_norm=a.input_norm,
        freeze_llm=bool(a.freeze_llm), use_struct_pairwise=bool(a.use_struct_pairwise),
        use_e_id=bool(a.use_e_id), use_rotate=bool(a.use_rotate), use_cplx_id=bool(a.use_cplx_id),
    ).to(C.DEV)
    m.load_state_dict(c["state_dict"])
    m.set_graphtext_embeddings(gt)
    m.eval()
    ctx = m.prepare_eval_context()

    @torch.no_grad()
    def _fn(q: np.ndarray, r_id: int, side: int) -> np.ndarray:
        R = kg.num_rels
        q_t = torch.as_tensor(q, dtype=torch.long, device=C.DEV)
        qr_t = torch.full_like(q_t, r_id + R if side == 0 else r_id)
        sc = m.score_all(q_t, qr_t, ctx=ctx)
        if blend != 0.0 and m.pairwise_scorer is not None:
            sc = sc + blend * m.pairwise_scores(q_t, qr_t)
        return sc.float().cpu().numpy()

    return _fn


def train_and_make_kge_scorer(kv: C.KGView, model_name: str, dim: int, lr: float, reg: float, seed: int):
    torch.manual_seed(seed)
    np.random.seed(seed)
    kg = kv.kg
    N, R = kg.num_nodes, kg.num_rels
    sched = default_schedule(kv.ds)
    train = np.asarray(kg.train_data, dtype=np.int64)
    recip = np.concatenate([train, np.stack([train[:, 2], train[:, 1] + R, train[:, 0]], 1)], 0)
    recip_t = torch.as_tensor(recip, dtype=torch.long, device=C.DEV)
    valid = np.asarray(kg.valid_data, dtype=np.int64)
    f_valid = FilterIndex(valid, kg.total_data)

    extra = {"train_triples": torch.as_tensor(train, dtype=torch.long)} if model_name == "RGCN" else {}
    m = MODELS[model_name](N, 2 * R, dim, **extra).to(C.DEV)
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    best = (-1.0, None)
    bad = 0
    for ep in range(1, sched["max_epochs"] + 1):
        m.train()
        perm = torch.randperm(len(recip_t), device=C.DEV)
        for s in range(0, len(perm), sched["batch"]):
            b = recip_t[perm[s : s + sched["batch"]]]
            ctx = m.prepare()
            sc = m.score_all(b[:, 0], b[:, 1], ctx)
            loss = F.cross_entropy(sc, b[:, 2], label_smoothing=0.05)
            if reg > 0 and m.uses_n3:
                loss = loss + reg * m.reg(b[:, 0], b[:, 1], b[:, 2])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        if ep % sched["eval_every"] == 0 or ep == sched["max_epochs"]:
            vr = full_ranks(m, valid, f_valid, R, C.DEV, batch=256)
            mrr = float((1.0 / vr).mean())
            if mrr > best[0]:
                best = (mrr, copy.deepcopy({k: v.detach().cpu() for k, v in m.state_dict().items()}))
                bad = 0
            else:
                bad += 1
                if bad >= sched["patience"]:
                    break
    m.load_state_dict(best[1])
    m.eval()
    ctx = m.prepare()

    @torch.no_grad()
    def _fn(q: np.ndarray, r_id: int, side: int) -> np.ndarray:
        q_t = torch.as_tensor(q, dtype=torch.long, device=C.DEV)
        qr_t = torch.full_like(q_t, r_id + R if side == 0 else r_id)
        return m.score_all(q_t, qr_t, ctx).float().cpu().numpy()

    return _fn


def make_klar_scorer(kv: C.KGView, ckpt_path: Path):
    sys.path.insert(0, str(ROOT / "klar"))
    from fuselinker_plus import data as fdata
    from klar.model.klar_net import KLaRLightningModule

    kg = kv.kg
    gt, _ = fdata.load_graphtext_embedding(kg.data_dir, kg.num_nodes, encoder="pubmedbert", version="full", embedding_tag="rich")
    train_pt = torch.from_numpy(np.asarray(kg.train_data, dtype=np.int64)).long()
    m = KLaRLightningModule(
        num_entities=kg.num_nodes, num_relations=kg.num_rels,
        text_embeddings=torch.as_tensor(gt, dtype=torch.float32),
        train_triples=train_pt, all_true_triples=torch.from_numpy(np.asarray(kg.total_data, dtype=np.int64)).long(),
        d_s=256, d=256, num_rgnn_layers=2, num_experts=64, top_k=4, num_negatives=128,
        lr=2e-3, weight_decay=1e-4, dropout=0.1,
    ).to(C.DEV)
    m.load_state_dict(torch.load(ckpt_path, map_location=C.DEV, weights_only=False))
    m.eval()
    with torch.no_grad():
        z_all, _, _ = m.compute_entity_representations()

    @torch.no_grad()
    def _fn(q: np.ndarray, r_id: int, side: int) -> np.ndarray:
        q_t = torch.as_tensor(q, dtype=torch.long, device=C.DEV)
        r_t = torch.full_like(q_t, r_id)
        if side == 0:
            return m.decoder.score_all_heads(z_all, r_t, q_t).float().cpu().numpy()
        return m.decoder.score_all_tails(z_all, q_t, r_t).float().cpu().numpy()

    return _fn


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="kegg50k")
    ap.add_argument("--rels", default="DRUG_TARGET_GENE,DISEASE_GENE")
    ap.add_argument("--encoders", default="pubmedbert,bert,flant5")
    ap.add_argument("--seeds", default="42,43,44")
    args = ap.parse_args()

    kv = C.KGView(args.dataset)
    seeds = [int(s) for s in args.seeds.split(",")]
    encoders = args.encoders.split(",")
    rels = args.rels.split(",")
    out: dict = {rel: {"n_edges": int(len(kv.subset("test", [rel]))), "models": {}} for rel in rels}

    # Train fast KGE rivals once per seed and score across all target relations
    for model_name, dim, lr, reg in [("RGCN", 400, 3e-3, 0.0), ("ComplEx", 400, 3e-3, 0.01)]:
        rks_by_rel: dict[str, list[np.ndarray]] = {rel: [] for rel in rels}
        for s in seeds:
            fn = train_and_make_kge_scorer(kv, model_name, dim, lr, reg, s)
            for rel in rels:
                tri = kv.subset("test", [rel])
                rks_by_rel[rel].append(C.rank_generic(kv, tri, fn, slot=True, tiebreak=False, batch=256))
            torch.cuda.empty_cache()
        for rel in rels:
            rks = rks_by_rel[rel]
            out[rel]["models"][model_name] = {
                "n_seeds": len(rks),
                "per_seed_mean": {k: float(np.mean([score_metrics(r)[k] for r in rks])) for k in ("MRR", "H@1", "H@3", "H@10", "MR")},
            }

    for rel in rels:
        tri = kv.subset("test", [rel])

        # PrismLink-Lite across encoders
        for enc in encoders:
            rks = []
            for s in seeds:
                ck = ROOT / "prismlink_lite" / "runs" / args.dataset / f"{enc}_s{s}_cs" / "best.pt"
                if ck.exists():
                    m, _, _ = C.load_lite(kv, str(ck))
                    rks.append(C.rank_generic(kv, tri, C.make_lite(m), slot=True, tiebreak=False, batch=256))
                    del m
                    torch.cuda.empty_cache()
            if rks:
                out[rel]["models"][f"PrismLink-Lite({enc})"] = {
                    "n_seeds": len(rks),
                    "per_seed_mean": {k: float(np.mean([score_metrics(r)[k] for r in rks])) for k in ("MRR", "H@1", "H@3", "H@10", "MR")},
                }

        # FL-MoE across encoders
        for enc in encoders:
            rks = []
            for s in seeds:
                ck = ROOT / "fuselinker_moe" / "out" / "ckpts" / f"{args.dataset}_{enc}_s{s}.pt"
                if not ck.exists():
                    ck = ROOT / "fuselinker_moe" / "out" / "ckpts" / f"{args.dataset}_{enc}_s{s}_a100_full.pt"
                if ck.exists():
                    rks.append(C.rank_generic(kv, tri, make_moe_scorer(kv, ck), slot=True, tiebreak=False, batch=256))
                    torch.cuda.empty_cache()
            if rks:
                out[rel]["models"][f"FL-MoE({enc})"] = {
                    "n_seeds": len(rks),
                    "per_seed_mean": {k: float(np.mean([score_metrics(r)[k] for r in rks])) for k in ("MRR", "H@1", "H@3", "H@10", "MR")},
                }

        # PrismLink v2
        rks = []
        for s in seeds:
            ck = ROOT / "fuselinker_v2" / "runs" / args.dataset / f"pubmedbert_s{s}_a100_full" / "best.pt"
            if ck.exists():
                rks.append(C.rank_generic(kv, tri, make_v2_scorer(kv, ck), slot=True, tiebreak=False, batch=256))
                torch.cuda.empty_cache()
        if rks:
            out[rel]["models"]["PrismLink(pubmedbert)"] = {
                "n_seeds": len(rks),
                "per_seed_mean": {k: float(np.mean([score_metrics(r)[k] for r in rks])) for k in ("MRR", "H@1", "H@3", "H@10", "MR")},
            }

        # KLaR
        rks = []
        for s in seeds:
            ck = ROOT / "klar" / "output" / args.dataset / f"KLaR_pubmedbert_s{s}_a100" / "best_model.pt"
            if ck.exists():
                rks.append(C.rank_generic(kv, tri, make_klar_scorer(kv, ck), slot=True, tiebreak=False, batch=256))
                torch.cuda.empty_cache()
        if rks:
            out[rel]["models"]["KLaR(pubmedbert)"] = {
                "n_seeds": len(rks),
                "per_seed_mean": {k: float(np.mean([score_metrics(r)[k] for r in rks])) for k in ("MRR", "H@1", "H@3", "H@10", "MR")},
            }

    out_dir = ROOT / "case-study" / "lite_cs" / "out"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_p = out_dir / f"learned_rivals_{args.dataset}_a100.json"
    out_p.write_text(json.dumps(out, indent=2))
    print(f"[Saved] {out_p}", flush=True)


if __name__ == "__main__":
    main()
