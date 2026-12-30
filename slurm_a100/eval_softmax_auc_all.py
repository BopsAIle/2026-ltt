#!/usr/bin/env python3
"""Standardized softmax probability ROC-AUC / PR-AUC (1:1 & 1:100) / AURC evaluator (P3.3).

Fixes the two fairness gaps in FL-MoE `tab:auc_aurc`:
  1. Adds RotatE on SuppKG (best KGE on SuppKG, previously omitted).
  2. Evaluates TransE (KEGG50k) and RGCN (Hetionet, SuppKG) under the EXACT same
     filtered softmax probability scale (including PR_1:100) instead of raw logits.
  3. Also evaluates PrismLink (fuselinker_v2) from saved checkpoints across all 4 KGs.

Supports `--part {kge_kegg,kge_het,kge_supp,prismlink}` so each part runs fast in a SLURM array.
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
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from baselines_kge.kge_models import MODELS  # noqa: E402
from baselines_kge.run_kge import FilterIndex, default_schedule, full_ranks  # noqa: E402
from fuselinker_moe.eval_auc_aurc import compute_aurc_metrics, fast_roc_pr_auc  # noqa: E402
from fuselinker_plus import data as fdata  # noqa: E402
from fuselinker_plus.evaluate import _known_index  # noqa: E402

OUT_DIR = ROOT / "fuselinker_moe" / "results"


def _sample_filtered_negatives(rng, uniq_nodes, b_np, side, neg_k, heads_map, tails_map):
    B = len(b_np)
    cands = uniq_nodes[rng.integers(0, len(uniq_nodes), size=(B, neg_k))]
    q_np = b_np[:, 2] if side == 0 else b_np[:, 0]
    r_np = b_np[:, 1]
    tbl = heads_map if side == 0 else tails_map
    for ri in range(B):
        ans_i = int(b_np[ri, 0] if side == 0 else b_np[ri, 2])
        key = (int(r_np[ri]), int(q_np[ri])) if side == 0 else (int(q_np[ri]), int(r_np[ri]))
        known = set(tbl.get(key, ()))
        known.add(ans_i)
        bad = np.fromiter((int(c) in known for c in cands[ri]), dtype=bool, count=neg_k)
        while bad.any():
            n_rep = int(bad.sum())
            cands[ri, bad] = uniq_nodes[rng.integers(0, len(uniq_nodes), size=n_rep)]
            bad = np.fromiter((int(c) in known for c in cands[ri]), dtype=bool, count=neg_k)
    return cands


@torch.no_grad()
def eval_softmax_metrics(score_fn, kg, test_triples, f_test, device, batch_size: int = 256, neg_k: int = 100) -> dict:
    N, R = kg.num_nodes, kg.num_rels
    E = len(test_triples)
    Q = 2 * E
    n_cand = (N - np.diff(f_test.offs)).astype(np.float64)
    tails_map, heads_map = _known_index(kg.total_data)
    rng = np.random.default_rng(0)
    uniq_nodes = np.unique(test_triples[:, [0, 2]])

    ranks = np.empty(Q, dtype=np.float64)
    pos_prob = np.empty(Q, dtype=np.float64)
    neg_prob = np.empty((Q, neg_k), dtype=np.float32)
    msp_conf = np.empty(Q, dtype=np.float64)
    margin_conf = np.empty(Q, dtype=np.float64)

    tt = torch.as_tensor(np.asarray(test_triples, dtype=np.int64), dtype=torch.long, device=device)
    for side in (0, 1):
        for s in range(0, E, batch_size):
            b = tt[s : s + batch_size]
            B = len(b)
            q_e, q_r, ans = (b[:, 2], b[:, 1] + R, b[:, 0]) if side == 0 else (b[:, 0], b[:, 1], b[:, 2])
            q0 = side * E + s
            sc = score_fn(q_e, q_r).float()
            tgt = sc.gather(1, ans.view(-1, 1))
            rows_f, cols_f = f_test.rows_cols(q0, q0 + B)
            if len(rows_f):
                sc[rows_f.to(device), cols_f.to(device)] = float("-inf")
            gt = (sc > tgt).sum(1).double()
            eq = (sc == tgt).sum(1).double() - 1.0
            ranks[q0 : q0 + B] = (1.0 + gt + 0.5 * eq.clamp_min(0.0)).cpu().numpy()

            cands_np = _sample_filtered_negatives(rng, uniq_nodes, test_triples[s : s + B], side, neg_k, heads_map, tails_map)
            cands_t = torch.as_tensor(cands_np, dtype=torch.long, device=device)
            probs = torch.softmax(sc, dim=1)
            pos_prob[q0 : q0 + B] = probs.gather(1, ans.view(-1, 1)).squeeze(1).cpu().numpy()
            neg_prob[q0 : q0 + B] = probs.gather(1, cands_t).cpu().numpy()
            top2 = torch.topk(probs, k=2, dim=1).values
            msp_conf[q0 : q0 + B] = top2[:, 0].cpu().numpy()
            margin_conf[q0 : q0 + B] = (top2[:, 0] - top2[:, 1]).cpu().numpy()

    rp = fast_roc_pr_auc(pos_prob, neg_prob)
    rp.pop("fpr_grid", None)
    rp.pop("tpr_grid", None)
    return {
        "MRR": float((1.0 / ranks).mean()),
        "H@1": float((ranks <= 1).mean()),
        "H@10": float((ranks <= 10).mean()),
        "AUC_rank": float((1.0 - (ranks - 1.0) / np.maximum(n_cand - 1.0, 1.0)).mean()),
        **rp,
        "aurc": {
            "msp": compute_aurc_metrics(msp_conf, ranks),
            "margin": compute_aurc_metrics(margin_conf, ranks),
        },
    }


def run_kge_job(ds: str, model_name: str, dim: int, lr: float, reg: float, batch_override: int | None, seeds: list[int], device) -> dict:
    kg = fdata.load_kg(ds)
    N, R = kg.num_nodes, kg.num_rels
    sched = default_schedule(ds)
    batch = batch_override or sched["batch"]
    train = np.asarray(kg.train_data, dtype=np.int64)
    recip = np.concatenate([train, np.stack([train[:, 2], train[:, 1] + R, train[:, 0]], 1)], 0)
    recip_t = torch.as_tensor(recip, dtype=torch.long, device=device)
    valid = np.asarray(kg.valid_data, dtype=np.int64)
    test = np.asarray(kg.test_data, dtype=np.int64)
    f_valid = FilterIndex(valid, kg.total_data)
    f_test = FilterIndex(test, kg.total_data)

    per_seed = {}
    for seed in seeds:
        torch.manual_seed(seed)
        np.random.seed(seed)
        extra = {"train_triples": torch.as_tensor(train, dtype=torch.long)} if model_name == "RGCN" else {}
        model = MODELS[model_name](N, 2 * R, dim, **extra).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=lr)
        best = (-1.0, None)
        bad = 0
        for ep in range(1, sched["max_epochs"] + 1):
            model.train()
            perm = torch.randperm(len(recip_t), device=device)
            for s in range(0, len(perm), batch):
                b = recip_t[perm[s : s + batch]]
                ctx = model.prepare()
                sc = model.score_all(b[:, 0], b[:, 1], ctx)
                loss = F.cross_entropy(sc, b[:, 2], label_smoothing=0.05)
                if reg > 0 and model.uses_n3:
                    loss = loss + reg * model.reg(b[:, 0], b[:, 1], b[:, 2])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            if ep % sched["eval_every"] == 0 or ep == sched["max_epochs"]:
                vr = full_ranks(model, valid, f_valid, R, device, batch=256)
                mrr = float((1.0 / vr).mean())
                if mrr > best[0]:
                    best = (mrr, copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()}))
                    bad = 0
                else:
                    bad += 1
                    if bad >= sched["patience"]:
                        break
        model.load_state_dict(best[1])
        model.eval()
        ctx = model.prepare()
        res = eval_softmax_metrics(lambda qe, qr, _m=model, _c=ctx: _m.score_all(qe, qr, _c), kg, test, f_test, device)
        per_seed[str(seed)] = res
        print(
            f"[KGE Softmax AUC] {ds} {model_name} s{seed}: MRR={res['MRR']:.4f} "
            f"ROC={res['roc_auc']:.4f} PR1:1={res['pr_auc_1v1']:.4f} PR1:100={res['pr_auc_1v100']:.4f}",
            flush=True,
        )

    keys = ("MRR", "H@1", "H@10", "AUC_rank", "roc_auc", "pr_auc_1v1", "pr_auc_1v100")
    mean = {k: float(np.mean([per_seed[str(s)][k] for s in seeds])) for k in keys}
    return {"data": ds, "model": model_name, "dim": dim, "lr": lr, "reg": reg, "seeds": seeds, "mean": mean, "per_seed": per_seed}


def eval_prismlink_v2(datasets: list[str], seeds: list[int], device) -> list[dict]:
    from fuselinker_v2.model import CompactRelationGraphV2, FuseLinkerV2
    from fuselinker_v2.structural import StructuralPairwiseEngine

    runs_dir = ROOT / "fuselinker_v2" / "runs"
    out = []
    for ds in datasets:
        per_seed = {}
        for seed in seeds:
            ckpt = None
            for tag in ("_a100_2l_ep4_full", "_a100_full", "_cs", "_v2_best", ""):
                cand = runs_dir / ds / f"pubmedbert_s{seed}{tag}" / "best.pt"
                if cand.exists():
                    ckpt = cand
                    break
            if ckpt is None:
                print(f"[SKIP PrismLink v2] missing ckpt for {ds} s{seed}", flush=True)
                continue
            c = torch.load(ckpt, map_location="cpu", weights_only=False)
            a = Namespace(**c["args"])
            blend = float(c["summary"]["pairwise_blend"])
            kg = fdata.load_kg(a.data)
            train = np.asarray(kg.train_data, dtype=np.int64)
            gt, _ = fdata.load_graphtext_embedding(kg.data_dir, kg.num_nodes, encoder=a.encoder, version="full", embedding_tag=a.embedding_tag)
            ne, _ = fdata.load_name_embedding(kg.data_dir, kg.num_nodes, encoder=a.encoder, embedding_tag=a.embedding_tag)
            cg = CompactRelationGraphV2(kg.num_nodes, kg.num_rels, train, device=device, rel_balance_alpha=0.5)
            se = StructuralPairwiseEngine(kg.num_nodes, kg.num_rels, train, ne, device=device, knn_k=a.knn_k, ppr_alpha=a.ppr_alpha)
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
            test = np.asarray(kg.test_data, dtype=np.int64)
            f_test = FilterIndex(test, kg.total_data)

            def _score(qe, qr, _m=m, _ctx=ctx, _b=blend):
                sc = _m.score_all(qe, qr, ctx=_ctx)
                if _b != 0.0 and _m.pairwise_scorer is not None:
                    sc = sc + _b * _m.pairwise_scores(qe, qr)
                return sc

            res = eval_softmax_metrics(_score, kg, test, f_test, device)
            per_seed[str(seed)] = res
            print(
                f"[PrismLink Softmax AUC] {ds} s{seed}: MRR={res['MRR']:.4f} "
                f"ROC={res['roc_auc']:.4f} PR1:1={res['pr_auc_1v1']:.4f} PR1:100={res['pr_auc_1v100']:.4f}",
                flush=True,
            )
        if per_seed:
            keys = ("MRR", "H@1", "H@10", "AUC_rank", "roc_auc", "pr_auc_1v1", "pr_auc_1v100")
            mean = {k: float(np.mean([v[k] for v in per_seed.values()])) for k in keys}
            out.append({"data": ds, "model": "PrismLink", "seeds": list(per_seed.keys()), "mean": mean, "per_seed": per_seed})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=["kge_kegg", "kge_het", "kge_supp", "prismlink"])
    ap.add_argument("--seeds", default="42,43,44")
    args = ap.parse_args()
    seeds = [int(x) for x in args.seeds.split(",")]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.part == "kge_kegg":
        results = [
            run_kge_job("kegg50k", "TransE", 400, 1e-3, 0.0, None, seeds, dev),
            run_kge_job("kegg50k", "RGCN", 400, 3e-3, 0.0, None, seeds, dev),
            run_kge_job("kegg50k", "ComplEx", 400, 3e-3, 0.01, None, seeds, dev),
            run_kge_job("kegg50k", "RotatE", 400, 1e-3, 0.0, None, seeds, dev),
        ]
    elif args.part == "kge_het":
        results = [
            run_kge_job("hetionet_aligned", "RGCN", 400, 1e-3, 0.0, 2048, seeds, dev),
            run_kge_job("hetionet_aligned", "RotatE", 400, 3e-3, 0.0, None, seeds, dev),
            run_kge_job("hetionet_aligned", "ComplEx", 400, 1e-3, 0.01, None, seeds, dev),
        ]
    elif args.part == "kge_supp":
        results = [
            run_kge_job("suppkg_v1", "RotatE", 400, 1e-3, 0.0, None, seeds, dev),
            run_kge_job("suppkg_v1", "RGCN", 400, 1e-3, 0.0, 2048, seeds, dev),
            run_kge_job("suppkg_v1", "ComplEx", 400, 1e-3, 0.01, None, seeds, dev),
        ]
    else:
        results = eval_prismlink_v2(["kegg50k", "hetionet_aligned", "suppkg_v1", "primekg"], seeds, dev)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_p = OUT_DIR / f"auc_aurc_std_{args.part}.json"
    out_p.write_text(json.dumps(results, indent=2))
    print(f"[Saved] {out_p} ({len(results)} entries)", flush=True)


if __name__ == "__main__":
    main()
