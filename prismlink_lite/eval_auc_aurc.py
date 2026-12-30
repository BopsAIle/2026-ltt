"""Ranking AUC, probability ROC/PR-AUC and selective-prediction AURC for PrismLink-Lite.

Mirrors the protocol of `fuselinker_moe/eval_auc_aurc.py` (and reuses its numpy helpers, since
this venv has no scikit-learn) so the PrismLink-Lite table is directly comparable with the
published FuseLinker-MoE one.

Three score variants are split out of ONE jointly-trained checkpoint -- nothing is retrained:
  lite         : score_all + blend * pairwise          (the deployed model)
  decoder_only : score_all with the pairwise term off  (ComplEx + semantic ComplEx + RotatE)
  struct_only  : the 5 structural channels alone

Usage:
  PYTHONPATH=. FuseLinker2026/.venv/bin/python prismlink_lite/eval_auc_aurc.py \
      --datasets kegg50k,hetionet_aligned,suppkg_v1 --seeds 42,43,44
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fuselinker_moe.eval_auc_aurc import compute_aurc_metrics, fast_roc_pr_auc  # noqa: E402
from fuselinker_plus import data as fdata  # noqa: E402
from fuselinker_plus.evaluate import _known_index  # noqa: E402
from prismlink_lite.evaluate import FilterIndex  # noqa: E402

VARIANTS = ("lite", "decoder_only", "struct_only")
CONFS = ("msp", "margin")
AURC_KEYS = ("AURC_@10", "E-AURC_@10", "AURC_MRR")
RUNS_DIR = ROOT / "prismlink_lite" / "runs"
RESULTS = ROOT / "prismlink_lite" / "results"


def load_lite_checkpoint(ckpt_path: Path, device):
    """Rebuild a trained PrismLink-Lite model from `best.pt`.

    Same construction as `case-study/lite_cs/scripts/common.py:load_lite`, inlined because that
    path is not importable as a module (hyphens in the directory name).
    Returns (model, kg, blend) where `blend` is the Stage-3 coefficient the run selected.
    """
    from argparse import Namespace

    from prismlink_lite.model import CompactRelationGraphV2, FuseLinkerV2
    from prismlink_lite.structural import StructuralPairwiseEngine

    c = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    a = Namespace(**c["args"])
    summ = c["summary"]
    kg = fdata.load_kg(a.data)
    train = np.asarray(kg.train_data, dtype=np.int64)
    gt, _ = fdata.load_graphtext_embedding(
        kg.data_dir, kg.num_nodes, encoder=a.encoder, version="full", embedding_tag=a.embedding_tag
    )
    ne, _ = fdata.load_name_embedding(kg.data_dir, kg.num_nodes, encoder=a.encoder, embedding_tag=a.embedding_tag)
    cg = CompactRelationGraphV2(kg.num_nodes, kg.num_rels, train, device=device, rel_balance_alpha=0.5)
    se = StructuralPairwiseEngine(
        kg.num_nodes, kg.num_rels, train, ne, device=device,
        knn_k=a.knn_k, ppr_alpha=a.ppr_alpha, use_ptype=bool(getattr(a, "use_ptype", 1)),
    )
    m = FuseLinkerV2(
        num_nodes=kg.num_nodes, num_rels=kg.num_rels, graphtext_embeddings=gt, name_embeddings=ne,
        train_degree=np.asarray(kg.train_degree, dtype=np.int64), compact_graph=cg, struct_engine=se,
        dim=a.dim, inter_dim=a.inter_dim, rgcn_layers=a.rgcn_layers, num_bases=a.num_bases,
        dropout=a.dropout, ppr_alpha=a.ppr_alpha, ppr_k=a.ppr_k, input_norm=a.input_norm,
        freeze_llm=bool(a.freeze_llm), use_struct_pairwise=bool(a.use_struct_pairwise),
        use_e_id=bool(a.use_e_id), use_rotate=bool(a.use_rotate), use_cplx_id=bool(a.use_cplx_id),
        use_appnp=bool(getattr(a, "use_appnp", 1)), use_knn_hom=bool(getattr(a, "use_knn_hom", 1)),
        use_slot=bool(getattr(a, "use_slot", 1)), simple_proj=bool(getattr(a, "simple_proj", 0)),
        channels=[int(x) for x in a.channels.split(",")] if getattr(a, "channels", "") else None,
    ).to(device)
    m.load_state_dict(c["state_dict"])
    m.set_graphtext_embeddings(gt)
    m.eval()
    return m, kg, float(summ["pairwise_blend"])


def _sample_filtered_negatives(rng, uniq_nodes, b_np, side, neg_k, heads_map, tails_map):
    """neg_k nodes per query that are not a known answer -- same scheme as the FL-MoE script."""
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
def evaluate_checkpoint(ckpt_path: Path, device, batch_size: int = 256, neg_k: int = 100) -> dict:
    model, kg, blend = load_lite_checkpoint(ckpt_path, device)
    N, R = kg.num_nodes, kg.num_rels

    test_triples = np.asarray(kg.test_data, dtype=np.int64)
    f_test = FilterIndex(test_triples, kg.total_data)
    n_cand = (N - np.diff(f_test.offs)).astype(np.float64)

    tails_map, heads_map = _known_index(kg.total_data)
    rng = np.random.default_rng(0)
    uniq_nodes = np.unique(test_triples[:, [0, 2]])

    E = len(test_triples)
    Q = 2 * E
    ranks_d = {v: np.empty(Q, dtype=np.float64) for v in VARIANTS}
    conf_d = {v: {c: np.empty(Q, dtype=np.float64) for c in CONFS} for v in VARIANTS}
    pos_d = {v: np.empty(Q, dtype=np.float64) for v in VARIANTS}
    neg_d = {v: np.empty((Q, neg_k), dtype=np.float32) for v in VARIANTS}
    q_rel = np.empty(Q, dtype=np.int64)
    q_deg = np.empty(Q, dtype=np.int64)

    ctx = model.prepare(drop_edge=0.0)
    tt = torch.as_tensor(test_triples, dtype=torch.long, device=device)
    model.set_pairwise_active(False)  # decoder-only baseline; the blend is applied by hand below

    for side in (0, 1):
        for s in range(0, E, batch_size):
            b = tt[s : s + batch_size]
            B = len(b)
            q_e, q_r, ans = (b[:, 2], b[:, 1] + R, b[:, 0]) if side == 0 else (b[:, 0], b[:, 1], b[:, 2])
            q0 = side * E + s

            s_dec = model.score_all(q_e, q_r, ctx).float()
            s_str = model.pairwise_scorer(model.struct_engine, q_e, q_r).float()
            score_map = {
                "lite": s_dec + blend * s_str,
                "decoder_only": s_dec,
                "struct_only": s_str,
            }

            q_rel[q0 : q0 + B] = q_r.cpu().numpy()
            q_deg[q0 : q0 + B] = kg.train_degree[q_e.cpu().numpy()]

            rows_f, cols_f = f_test.rows_cols(q0, q0 + B)
            rf = rows_f.to(device) if len(rows_f) else None
            cf = cols_f.to(device) if len(rows_f) else None

            cands_t = torch.as_tensor(
                _sample_filtered_negatives(
                    rng, uniq_nodes, test_triples[s : s + B], side, neg_k, heads_map, tails_map
                ),
                dtype=torch.long,
                device=device,
            )

            for vname, raw in score_map.items():
                sc = raw.clone()
                tgt = sc.gather(1, ans.view(-1, 1)).clone()
                pos_d[vname][q0 : q0 + B] = tgt.squeeze(1).cpu().numpy()
                neg_d[vname][q0 : q0 + B] = sc.gather(1, cands_t).cpu().numpy()

                if rf is not None:
                    sc[rf, cf] = float("-inf")
                gt = (sc > tgt).sum(1).double()
                eq = (sc == tgt).sum(1).double() - 1.0
                ranks_d[vname][q0 : q0 + B] = (1.0 + gt + 0.5 * eq).cpu().numpy()

                top2, _ = torch.topk(sc, k=2, dim=1)
                conf_d[vname]["margin"][q0 : q0 + B] = (top2[:, 0] - top2[:, 1]).cpu().numpy()
                lse = torch.logsumexp(sc, dim=1)
                conf_d[vname]["msp"][q0 : q0 + B] = torch.exp(top2[:, 0] - lse).cpu().numpy()

    out = {"blend": float(blend), "n_queries": int(Q), "mean_candidates": float(n_cand.mean())}
    for v in VARIANTS:
        r = ranks_d[v]
        out[v] = {
            "MRR": float((1.0 / r).mean()),
            "H@1": float((r <= 1).mean()),
            "H@10": float((r <= 10).mean()),
            "MR": float(r.mean()),
            "AUC_rank": float((1.0 - (r - 1.0) / np.maximum(n_cand - 1.0, 1.0)).mean()),
            **fast_roc_pr_auc(pos_d[v], neg_d[v]),
            "aurc": {c: compute_aurc_metrics(conf_d[v][c], r) for c in CONFS},
        }
        out[v].pop("fpr_grid", None)
        out[v].pop("tpr_grid", None)
    out["_per_query"] = {"rel": q_rel.tolist(), "deg": q_deg.tolist(), "ranks_lite": ranks_d["lite"].tolist()}
    return out


def kge_auc_rank(dataset: str) -> dict:
    """AUC_rank for every saved KGE/GNN baseline rank file of one dataset."""
    from fuselinker_plus import data as fdata

    kg = fdata.load_kg(dataset)
    fidx = FilterIndex(np.asarray(kg.test_data, dtype=np.int64), kg.total_data)
    n_cand = (kg.num_nodes - np.diff(fidx.offs)).astype(np.float64)
    res: dict[str, list[float]] = {}
    for f in sorted((ROOT / "baselines_kge" / "out" / "ranks").glob(f"{dataset}__*.npz")):
        model_name = f.name.split("__")[1]
        r = np.load(f)["ranks"].astype(np.float64)
        if len(r) != len(n_cand):
            continue
        res.setdefault(model_name, []).append(
            float((1.0 - (r - 1.0) / np.maximum(n_cand - 1.0, 1.0)).mean())
        )
    return {k: {"auc_rank_mean": float(np.mean(v)), "n_runs": len(v)} for k, v in res.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="kegg50k,hetionet_aligned,suppkg_v1")
    ap.add_argument("--seeds", default="42,43,44")
    ap.add_argument("--encoder", default="pubmedbert")
    ap.add_argument("--tag", default="_cs")
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--out", default=str(RESULTS / "auc_aurc_lite.json"))
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    report: dict = {}
    for ds in args.datasets.split(","):
        per_seed = {}
        for seed in args.seeds.split(","):
            ckpt = RUNS_DIR / ds / f"{args.encoder}_s{seed}{args.tag}" / "best.pt"
            if not ckpt.exists():
                for fb_tag in ("_a100_2l_ep4_full", "_cs", "_a100_full", ""):
                    cand = RUNS_DIR / ds / f"{args.encoder}_s{seed}{fb_tag}" / "best.pt"
                    if cand.exists():
                        ckpt = cand
                        break
            if not ckpt.exists():
                print(f"[SKIP] {ckpt} missing")
                continue
            print(f"[RUN ] {ds} seed {seed}", flush=True)
            per_seed[seed] = evaluate_checkpoint(ckpt, device, batch_size=args.batch_size)
        if not per_seed:
            continue
        agg = {}
        for v in VARIANTS:
            keys = ("MRR", "H@1", "H@10", "MR", "AUC_rank", "roc_auc", "pr_auc_1v1", "pr_auc_1v100")
            agg[v] = {k: float(np.mean([per_seed[s][v][k] for s in per_seed])) for k in keys}
            for c in CONFS:
                for m in AURC_KEYS:
                    vals = [per_seed[s][v]["aurc"][c].get(m) for s in per_seed]
                    if all(x is not None for x in vals):
                        agg[v][f"{m}({c})"] = float(np.mean(vals))
        report[ds] = {"n_seeds": len(per_seed), "lite_variants": agg, "kge_auc_rank": kge_auc_rank(ds)}
        # per-query arrays only from the first seed, for the per-relation analysis in analyze.py
        first = sorted(per_seed)[0]
        report[ds]["per_query_seed"] = first
        report[ds]["per_query"] = per_seed[first]["_per_query"]

    Path(args.out).write_text(json.dumps(report, indent=2))
    for ds, r in report.items():
        print(f"\n== {ds} ({r['n_seeds']} seeds) ==")
        for v in VARIANTS:
            a = r["lite_variants"][v]
            print(f"  {v:13s} MRR={a['MRR']:.4f} AUC_rank={a['AUC_rank']:.5f} ROC={a['roc_auc']:.4f} PR1:100={a['pr_auc_1v100']:.4f}")
        top = sorted(r["kge_auc_rank"].items(), key=lambda kv: -kv[1]["auc_rank_mean"])[:3]
        for k, v in top:
            print(f"  [KGE] {k:12s} AUC_rank={v['auc_rank_mean']:.5f} ({v['n_runs']} runs)")


if __name__ == "__main__":
    main()
