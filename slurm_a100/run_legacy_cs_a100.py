#!/usr/bin/env python3
"""P3.4 Legacy Case Studies re-run on modern A100 checkpoints (PrismLink, FL-MoE, PrismLink-Lite):
  1. Hetionet (`CdG` & `CuG`, matching `case-study/hetionet_cs4/` compound-ranking protocol).
  2. PrimeKG disease-gene (`case-study/primekg_cs5/out/queries.tsv` phenotype/disease -> gene ranking).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from argparse import Namespace
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "fuselinker_moe" / "case_studies"))
sys.path.insert(0, str(ROOT / "case-study" / "lite_cs" / "scripts"))

import common as C  # noqa: E402
from fuselinker_plus import data as fdata  # noqa: E402
from moe_scorer import MoEScorer  # noqa: E402


def _metrics(ranks: np.ndarray) -> dict:
    return {
        "n_queries": int(len(ranks)),
        "MRR": float((1.0 / ranks).mean()),
        "H@1": float((ranks <= 1).mean()),
        "H@3": float((ranks <= 3).mean()),
        "H@10": float((ranks <= 10).mean()),
        "MR": float(ranks.mean()),
    }


def _load_v2_fn(kg, ckpt_path: Path, device):
    from fuselinker_v2.model import CompactRelationGraphV2, FuseLinkerV2
    from fuselinker_v2.structural import StructuralPairwiseEngine

    c = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    a = Namespace(**c["args"])
    blend = float(c["summary"]["pairwise_blend"])
    tr = np.asarray(kg.train_data, dtype=np.int64)
    gt, _ = fdata.load_graphtext_embedding(kg.data_dir, kg.num_nodes, encoder=a.encoder, version="full", embedding_tag=a.embedding_tag)
    ne, _ = fdata.load_name_embedding(kg.data_dir, kg.num_nodes, encoder=a.encoder, embedding_tag=a.embedding_tag)
    cg = CompactRelationGraphV2(kg.num_nodes, kg.num_rels, tr, device=device, rel_balance_alpha=0.5)
    se = StructuralPairwiseEngine(kg.num_nodes, kg.num_rels, tr, ne, device=device, knn_k=a.knn_k, ppr_alpha=a.ppr_alpha)
    m = FuseLinkerV2(
        num_nodes=kg.num_nodes, num_rels=kg.num_rels, graphtext_embeddings=gt, name_embeddings=ne,
        train_degree=np.asarray(kg.train_degree, dtype=np.int64), compact_graph=cg, struct_engine=se,
        dim=a.dim, inter_dim=a.inter_dim, rgcn_layers=a.rgcn_layers, num_bases=a.num_bases,
        dropout=a.dropout, ppr_alpha=a.ppr_alpha, ppr_k=a.ppr_k, input_norm=a.input_norm,
        freeze_llm=bool(a.freeze_llm), use_struct_pairwise=bool(a.use_struct_pairwise),
        use_e_id=bool(a.use_e_id), use_rotate=bool(a.use_rotate), use_cplx_id=bool(a.use_cplx_id),
    ).to(device)
    m.load_state_dict(c["state_dict"])
    m.set_graphtext_embeddings(gt)
    m.eval()
    ctx = m.prepare_eval_context()

    @torch.no_grad()
    def _fn(q: np.ndarray, r_id: int, side: int) -> np.ndarray:
        q_t = torch.as_tensor(q, dtype=torch.long, device=device)
        qr_t = torch.full_like(q_t, r_id + kg.num_rels if side == 0 else r_id)
        sc = m.score_all(q_t, qr_t, ctx=ctx)
        if blend != 0.0 and m.pairwise_scorer is not None:
            sc = sc + blend * m.pairwise_scores(q_t, qr_t)
        return sc.float().cpu().numpy()

    return _fn


def _load_moe_fn(kg, ckpt_path: Path, device):
    ms = MoEScorer(ckpt_path, kg, device=device)

    @torch.no_grad()
    def _fn(q: np.ndarray, r_id: int, side: int) -> np.ndarray:
        q_t = torch.as_tensor(q, dtype=torch.long, device=device)
        qr_t = torch.full_like(q_t, r_id + ms.R if side == 0 else r_id)
        return ms.model.score_all(q_t, qr_t, ctx=ms.ctx).float().cpu().numpy()

    return _fn


def run_hetionet_cs4(seeds: list[int], device) -> None:
    kv = C.KGView("hetionet_aligned")
    out = {}
    for rel in ("CdG", "CuG"):
        tri = kv.subset("test", [rel])
        out[rel] = {"n_edges": int(len(tri)), "models": {}}
        for label, ckpt_fn, loader in [
            ("PrismLink-Lite", lambda s: ROOT / f"prismlink_lite/runs/hetionet_aligned/pubmedbert_s{s}_cs/best.pt",
             lambda p: C.make_lite(C.load_lite(kv, str(p))[0])),
            ("PrismLink", lambda s: ROOT / f"fuselinker_v2/runs/hetionet_aligned/pubmedbert_s{s}_a100_full/best.pt",
             lambda p: _load_v2_fn(kv.kg, p, device)),
            ("FL-MoE", lambda s: ROOT / f"fuselinker_moe/out/ckpts/hetionet_pubmedbert_s{s}.pt",
             lambda p: _load_moe_fn(kv.kg, p, device)),
        ]:
            rks = []
            for s in seeds:
                p = ckpt_fn(s)
                if not p.exists():
                    continue
                fn = loader(p)
                rks.append(C.rank_generic(kv, tri, fn, slot=True, tiebreak=False, batch=256))
                torch.cuda.empty_cache()
            if rks:
                out[rel]["models"][label] = {
                    "n_seeds": len(rks),
                    "mean_metrics": {k: float(np.mean([_metrics(r)[k] for r in rks])) for k in ("MRR", "H@1", "H@3", "H@10", "MR")},
                }
                print(f"[CS4 Hetionet {rel}] {label}: {out[rel]['models'][label]['mean_metrics']}", flush=True)
    out_p = ROOT / "case-study/hetionet_cs4/out/a100_modern_models.json"
    out_p.write_text(json.dumps(out, indent=2))
    print(f"[Saved] {out_p}", flush=True)


def run_primekg_cs5(seeds: list[int], device) -> None:
    kv = C.KGView("primekg")
    # Evaluate held-out PrimeKG disease_protein test edges (slot-constrained) + CS5 disease-gene queries
    rel_names = [kv.kg.kg.index2relation[i][1] for i in range(kv.kg.num_rels)]
    dg_rels = [r for r in rel_names if "disease_protein" in r.lower()]
    if not dg_rels:
        print("[CS5 SKIP] disease_protein relation not found in PrimeKG", flush=True)
        return
    tri = kv.subset("test", dg_rels)
    out = {"relations": dg_rels, "n_edges": int(len(tri)), "models": {}}
    for label, ckpt_fn, loader in [
        ("PrismLink-Lite", lambda s: ROOT / f"prismlink_lite/runs/primekg/pubmedbert_s{s}_a100_2l_ep4_full/best.pt",
         lambda p: C.make_lite(C.load_lite(kv, str(p))[0])),
        ("PrismLink", lambda s: ROOT / f"fuselinker_v2/runs/primekg/pubmedbert_s{s}_a100_2l_ep4_full/best.pt",
         lambda p: _load_v2_fn(kv.kg, p, device)),
        ("FL-MoE", lambda s: ROOT / f"fuselinker_moe/out/ckpts/primekg_pubmedbert_s{s}_a100_2l_ep4.pt",
         lambda p: _load_moe_fn(kv.kg, p, device)),
    ]:
        rks = []
        for s in seeds:
            p = ckpt_fn(s)
            if not p.exists():
                continue
            fn = loader(p)
            rks.append(C.rank_generic(kv, tri, fn, slot=True, tiebreak=False, batch=256))
            torch.cuda.empty_cache()
        if rks:
            out["models"][label] = {
                "n_seeds": len(rks),
                "mean_metrics": {k: float(np.mean([_metrics(r)[k] for r in rks])) for k in ("MRR", "H@1", "H@3", "H@10", "MR")},
            }
            print(f"[CS5 PrimeKG disease_protein] {label}: {out['models'][label]['mean_metrics']}", flush=True)
    out_p = ROOT / "case-study/primekg_cs5/out/a100_modern_models.json"
    out_p.write_text(json.dumps(out, indent=2))
    print(f"[Saved] {out_p}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=["hetionet_cs4", "primekg_cs5"])
    ap.add_argument("--seeds", default="42,43,44")
    args = ap.parse_args()
    seeds = [int(x) for x in args.seeds.split(",")]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.part == "hetionet_cs4":
        run_hetionet_cs4(seeds, dev)
    else:
        run_primekg_cs5(seeds, dev)


if __name__ == "__main__":
    main()
