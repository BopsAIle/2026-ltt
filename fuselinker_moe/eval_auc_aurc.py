"""Comprehensive AUC, AURC (Selective Risk-Coverage), Expert Synergy, Router & Blend Evaluation."""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fuselinker_plus import data as fdata  # noqa: E402
from fuselinker_plus.evaluate import _known_index, slice_masks  # noqa: E402
from fuselinker_v2.evaluate import FilterIndex  # noqa: E402
from fuselinker_moe.model import FuseLinkerMoE, RelationGraph  # noqa: E402
from fuselinker_moe.path_expert import CompactPathEngine  # noqa: E402


def compute_aurc_metrics(conf: np.ndarray, ranks: np.ndarray) -> dict:
    """Compute AURC, E-AURC, and 20-point Risk-Coverage curves for @1, @10, and MRR risk."""
    Q = len(ranks)
    order = np.argsort(-conf, kind="mergesort")
    r_sorted = ranks[order]

    risk_1 = (r_sorted > 1).astype(np.float64)
    risk_10 = (r_sorted > 10).astype(np.float64)
    risk_mrr = 1.0 - (1.0 / r_sorted)

    denom = np.arange(1, Q + 1, dtype=np.float64)

    def _aurc(risk_arr: np.ndarray):
        cum = np.cumsum(risk_arr) / denom
        aurc = float(cum.mean())
        oracle_arr = np.sort(risk_arr)
        aurc_oracle = float((np.cumsum(oracle_arr) / denom).mean())
        return aurc, aurc - aurc_oracle, cum

    aurc_1, eaurc_1, rc_1 = _aurc(risk_1)
    aurc_10, eaurc_10, rc_10 = _aurc(risk_10)
    aurc_mrr, eaurc_mrr, rc_mrr = _aurc(risk_mrr)

    cov_grid = np.linspace(0.05, 1.0, 20)
    idx_grid = np.clip((cov_grid * Q).astype(int) - 1, 0, Q - 1)
    return {
        "AURC_@1": aurc_1,
        "E-AURC_@1": eaurc_1,
        "AURC_@10": aurc_10,
        "E-AURC_@10": eaurc_10,
        "AURC_MRR": aurc_mrr,
        "E-AURC_MRR": eaurc_mrr,
        "cov_grid": [round(float(c), 4) for c in cov_grid],
        "rc_@1": [round(float(rc_1[i]), 6) for i in idx_grid],
        "rc_@10": [round(float(rc_10[i]), 6) for i in idx_grid],
        "rc_MRR": [round(float(rc_mrr[i]), 6) for i in idx_grid],
        "sel_MRR_at_20_50_80_100": [
            round(float(1.0 - rc_mrr[int(0.2 * Q) - 1]), 5),
            round(float(1.0 - rc_mrr[int(0.5 * Q) - 1]), 5),
            round(float(1.0 - rc_mrr[int(0.8 * Q) - 1]), 5),
            round(float(1.0 - rc_mrr[-1]), 5),
        ],
        "sel_H10_at_20_50_80_100": [
            round(float(1.0 - rc_10[int(0.2 * Q) - 1]), 5),
            round(float(1.0 - rc_10[int(0.5 * Q) - 1]), 5),
            round(float(1.0 - rc_10[int(0.8 * Q) - 1]), 5),
            round(float(1.0 - rc_10[-1]), 5),
        ],
    }


def _numpy_roc_pr(pos: np.ndarray, neg: np.ndarray, n_roc_pts: int = 25):
    y = np.concatenate([np.ones(len(pos), dtype=np.int8), np.zeros(len(neg), dtype=np.int8)])
    s = np.concatenate([pos, neg])
    order = np.argsort(-s, kind="mergesort")
    y_ord = y[order]
    tp = np.cumsum(y_ord)
    fp = np.cumsum(1 - y_ord)
    tpr = tp / max(len(pos), 1)
    fpr = fp / max(len(neg), 1)
    roc_auc = float(np.trapz(tpr, fpr))
    prec = tp / np.arange(1, len(y_ord) + 1)
    pr_auc = float(np.sum(prec[y_ord == 1]) / max(len(pos), 1))
    grid = np.linspace(0.0, 1.0, n_roc_pts)
    tpr_grid = np.interp(grid, fpr, tpr)
    return roc_auc, pr_auc, grid, tpr_grid


def fast_roc_pr_auc(pos_scores: np.ndarray, neg_scores: np.ndarray, n_roc_pts: int = 25) -> dict:
    """Exact global ROC-AUC & PR-AUC (both 1:K and balanced 1:1)."""
    pos = np.asarray(pos_scores, dtype=np.float64)
    neg_2d = np.asarray(neg_scores, dtype=np.float64)
    neg = neg_2d.reshape(-1)
    neg1 = neg_2d[:, 0] if neg_2d.ndim == 2 else neg[: len(pos)]

    roc_auc, pr_auc_100, grid, tpr_grid = _numpy_roc_pr(pos, neg, n_roc_pts=n_roc_pts)
    roc_auc_1v1, pr_auc_1v1, _, _ = _numpy_roc_pr(pos, neg1, n_roc_pts=n_roc_pts)
    return {
        "roc_auc": roc_auc,
        "roc_auc_1v1": roc_auc_1v1,
        "pr_auc_1v100": pr_auc_100,
        "pr_auc_1v1": pr_auc_1v1,
        "fpr_grid": [round(float(x), 4) for x in grid],
        "tpr_grid": [round(float(x), 5) for x in tpr_grid],
    }


def load_flmoe_from_ckpt(ckpt_path: Path, device: torch.device):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    args = ckpt["args"]
    ds = args["data"]
    enc = args["encoder"]
    kg = fdata.load_kg(ds)
    N, R = kg.num_nodes, kg.num_rels

    full_gt_emb, _ = fdata.load_graphtext_embedding(kg.data_dir, N, encoder=enc, version="full", embedding_tag="rich")
    name_emb, _ = fdata.load_name_embedding(kg.data_dir, N, encoder=enc, embedding_tag="rich")
    rg = RelationGraph(N, R, kg.train_data, device=device)
    pe = CompactPathEngine(N, R, kg.train_data, name_emb, device=device, use_ptype=bool(args.get("use_ptype", 1)))

    model = FuseLinkerMoE(
        num_nodes=N,
        num_rels=R,
        graphtext_embeddings=full_gt_emb,
        name_embeddings=name_emb,
        train_degree=kg.train_degree,
        rel_graph=rg,
        path_engine=pe,
        dim=int(args["dim"]),
        rgcn_layers=int(args["rgcn_layers"]),
        num_bases=int(args["num_bases"]),
        dropout=float(args.get("dropout", 0.2)),
        use_ind_expert=bool(args.get("use_ind_expert", 1)),
        use_rotate_expert=bool(args.get("use_rotate_expert", 1)),
        fixed_router=bool(args.get("fixed_router", 0)),
        router_min=float(args.get("router_min", 0.15)),
        homolog_impute=bool(args.get("homolog_impute", 1)),
    ).to(device)
    model.load_state_dict(ckpt["state_dict"])
    blend = float(ckpt.get("summary", {}).get("path_blend", model.path_blend.item()))
    model.set_path_active(blend > 0.0, blend=blend)
    model.eval()
    return model, kg, ckpt, blend


@torch.no_grad()
def evaluate_flmoe_checkpoint(ckpt_path: Path, device: torch.device, batch_size: int = 256, neg_k: int = 100) -> dict:
    model, kg, ckpt, blend = load_flmoe_from_ckpt(ckpt_path, device)
    N, R = kg.num_nodes, kg.num_rels
    args = ckpt["args"]
    ds = args["data"]

    rel2id_p = Path(kg.data_dir) / "index2relation.pkl"
    id2rel = pickle.load(open(rel2id_p, "rb")) if rel2id_p.exists() else {i: f"rel_{i}" for i in range(R)}

    test_triples = kg.test_data
    if args.get("test_subset") and len(test_triples) > int(args["test_subset"]):
        test_triples = test_triples[np.random.RandomState(42).choice(len(test_triples), int(args["test_subset"]), replace=False)]
    f_test = FilterIndex(test_triples, kg.total_data)
    n_cand = (N - np.diff(f_test.offs)).astype(np.float64)

    valid_triples = kg.valid_data
    vs = int(args.get("valid_subset") or 0)
    if vs and len(valid_triples) > vs:
        valid_triples = valid_triples[np.random.RandomState(0).choice(len(valid_triples), vs, replace=False)]
    f_valid = FilterIndex(valid_triples, kg.total_data)

    tails_map, heads_map = _known_index(kg.total_data)
    rng = np.random.default_rng(0)
    uniq_nodes = np.unique(test_triples[:, [0, 2]])

    variants = ("fl_moe", "neural_moe", "sem_complex", "rotate", "path_4ch")
    E = len(test_triples)
    Q = 2 * E

    ranks_d = {v: np.empty(Q, dtype=np.float64) for v in variants}
    conf_d = {v: {c: np.empty(Q, dtype=np.float64) for c in ("margin", "msp", "neg_entropy", "max_logit")} for v in variants}
    pos_sc_d = {v: np.empty(Q, dtype=np.float64) for v in variants}
    neg_sc_d = {v: np.empty((Q, neg_k), dtype=np.float32) for v in variants}

    pi_all = np.empty((Q, 2), dtype=np.float64)
    q_deg_all = np.empty(Q, dtype=np.int64)
    q_rel_all = np.empty(Q, dtype=np.int64)

    blends = [0.0, 0.20, 0.40, 0.65, 0.90, 1.25, 1.65, 2.15, 2.75, 3.50, 4.50]
    sweep_test = {b: np.empty(Q, dtype=np.float64) for b in blends}
    sweep_test_margin = {b: np.empty(Q, dtype=np.float64) for b in blends}

    ctx = model.prepare(drop_edge=0.0)
    tt = torch.as_tensor(np.asarray(test_triples, dtype=np.int64), dtype=torch.long, device=device)

    for side in (0, 1):
        for s in range(0, E, batch_size):
            b = tt[s : s + batch_size]
            B = len(b)
            q_e, q_r, ans = (b[:, 2], b[:, 1] + R, b[:, 0]) if side == 0 else (b[:, 0], b[:, 1], b[:, 2])
            q0 = side * E + s

            s_ind, s_rot, pi = model.score_experts(q_e, q_r, ctx)
            s_neural = 2.0 * (pi[:, 0:1] * s_ind + pi[:, 1:2] * s_rot)
            s_path = model.path_scorer(model.path_engine, q_e, q_r).float()
            s_full = s_neural + blend * s_path

            pi_all[q0 : q0 + B] = pi.cpu().numpy()
            q_deg_all[q0 : q0 + B] = kg.train_degree[q_e.cpu().numpy()]
            q_rel_all[q0 : q0 + B] = q_r.cpu().numpy()

            rows_f, cols_f = f_test.rows_cols(q0, q0 + B)
            rf = rows_f.to(device) if len(rows_f) else None
            cf = cols_f.to(device) if len(rows_f) else None

            # Sample filtered negatives for cross-query ROC/PR-AUC
            cands_np = uniq_nodes[rng.integers(0, len(uniq_nodes), size=(B, neg_k))]
            b_np = test_triples[s : s + B]
            q_np = b_np[:, 2] if side == 0 else b_np[:, 0]
            r_np = b_np[:, 1]
            tbl = heads_map if side == 0 else tails_map
            for ri in range(B):
                ans_i = int(b_np[ri, 0] if side == 0 else b_np[ri, 2])
                known_set = set(tbl.get((int(r_np[ri]), int(q_np[ri])) if side == 0 else (int(q_np[ri]), int(r_np[ri])), ()))
                known_set.add(ans_i)
                bad = np.fromiter((int(c) in known_set for c in cands_np[ri]), dtype=bool, count=neg_k)
                while bad.any():
                    n_rep = int(bad.sum())
                    cands_np[ri, bad] = uniq_nodes[rng.integers(0, len(uniq_nodes), size=n_rep)]
                    bad = np.fromiter((int(c) in known_set for c in cands_np[ri]), dtype=bool, count=neg_k)
            cands_t = torch.as_tensor(cands_np, dtype=torch.long, device=device)

            score_map = {
                "fl_moe": s_full,
                "neural_moe": s_neural,
                "sem_complex": s_ind,
                "rotate": s_rot,
                "path_4ch": s_path,
            }

            for vname, raw_sc in score_map.items():
                sc = raw_sc.float().clone()
                tgt = sc.gather(1, ans.view(-1, 1)).clone()
                pos_sc_d[vname][q0 : q0 + B] = tgt.squeeze(1).cpu().numpy()
                neg_sc_d[vname][q0 : q0 + B] = sc.gather(1, cands_t).cpu().numpy()

                if rf is not None:
                    sc[rf, cf] = float("-inf")
                gt = (sc > tgt).sum(1).double()
                eq = (sc == tgt).sum(1).double() - 1.0
                ranks_d[vname][q0 : q0 + B] = (1.0 + gt + 0.5 * eq).cpu().numpy()

                # Confidence scores over unfiltered candidate pool (with target ans kept in sc!)
                top2, _ = torch.topk(sc, k=2, dim=1)
                conf_d[vname]["margin"][q0 : q0 + B] = (top2[:, 0] - top2[:, 1]).cpu().numpy()
                conf_d[vname]["max_logit"][q0 : q0 + B] = top2[:, 0].cpu().numpy()
                # Safe softmax on valid candidates
                lse = torch.logsumexp(sc, dim=1)
                conf_d[vname]["msp"][q0 : q0 + B] = torch.exp(top2[:, 0] - lse).cpu().numpy()
                probs = torch.softmax(sc, dim=1)
                log_probs = torch.where(probs > 0, torch.log(probs.clamp(min=1e-12)), torch.zeros_like(probs))
                conf_d[vname]["neg_entropy"][q0 : q0 + B] = (probs * log_probs).sum(1).cpu().numpy()

            # Blend sweep on test
            for bl in blends:
                sc_b = (s_neural + bl * s_path).float()
                tgt_b = sc_b.gather(1, ans.view(-1, 1)).clone()
                if rf is not None:
                    sc_b[rf, cf] = float("-inf")
                gt_b = (sc_b > tgt_b).sum(1).double()
                eq_b = (sc_b == tgt_b).sum(1).double() - 1.0
                sweep_test[bl][q0 : q0 + B] = (1.0 + gt_b + 0.5 * eq_b).cpu().numpy()
                t2_b, _ = torch.topk(sc_b, k=2, dim=1)
                sweep_test_margin[bl][q0 : q0 + B] = (t2_b[:, 0] - t2_b[:, 1]).cpu().numpy()

    # Valid blend sweep
    E_v = len(valid_triples)
    vt = torch.as_tensor(np.asarray(valid_triples, dtype=np.int64), dtype=torch.long, device=device)
    sweep_valid = {b: np.empty(2 * E_v, dtype=np.float64) for b in blends}
    for side in (0, 1):
        for s in range(0, E_v, batch_size):
            b = vt[s : s + batch_size]
            B = len(b)
            q_e, q_r, ans = (b[:, 2], b[:, 1] + R, b[:, 0]) if side == 0 else (b[:, 0], b[:, 1], b[:, 2])
            q0 = side * E_v + s
            s_ind, s_rot, pi = model.score_experts(q_e, q_r, ctx)
            s_neural = 2.0 * (pi[:, 0:1] * s_ind + pi[:, 1:2] * s_rot)
            s_path = model.path_scorer(model.path_engine, q_e, q_r).float()
            rows_f, cols_f = f_valid.rows_cols(q0, q0 + B)
            rf = rows_f.to(device) if len(rows_f) else None
            cf = cols_f.to(device) if len(rows_f) else None
            for bl in blends:
                sc_b = (s_neural + bl * s_path).float()
                tgt_b = sc_b.gather(1, ans.view(-1, 1)).clone()
                if rf is not None:
                    sc_b[rf, cf] = float("-inf")
                gt_b = (sc_b > tgt_b).sum(1).double()
                eq_b = (sc_b == tgt_b).sum(1).double() - 1.0
                sweep_valid[bl][q0 : q0 + B] = (1.0 + gt_b + 0.5 * eq_b).cpu().numpy()

    # Summarize variants
    variant_res = {}
    for vname in variants:
        r = ranks_d[vname]
        auc_rank = float((1.0 - (r - 1.0) / np.maximum(n_cand - 1.0, 1.0)).mean())
        roc_pr = fast_roc_pr_auc(pos_sc_d[vname], neg_sc_d[vname])
        aurc_by_conf = {}
        for cname in ("margin", "msp", "neg_entropy", "max_logit"):
            aurc_by_conf[cname] = compute_aurc_metrics(conf_d[vname][cname], r)
        variant_res[vname] = {
            "MRR": float((1.0 / r).mean()),
            "H@1": float((r <= 1).mean()),
            "H@3": float((r <= 3).mean()),
            "H@10": float((r <= 10).mean()),
            "MR": float(r.mean()),
            "AUC_rank": auc_rank,
            **roc_pr,
            "aurc": aurc_by_conf,
        }

    # Slice breakdown for fl_moe (AUC_rank + AURC)
    sm = slice_masks(test_triples, kg.train_degree > 0)
    slice_res = {}
    for sname in ("c1_train_seen", "c2_one_seen", "c3_both_unseen", "c4_overall"):
        qm = np.concatenate([sm[sname], sm[sname]])
        if not qm.any():
            continue
        r_s = ranks_d["fl_moe"][qm]
        nc_s = n_cand[qm]
        slice_res[sname] = {
            "n_queries": int(qm.sum()),
            "MRR": float((1.0 / r_s).mean()),
            "AUC_rank": float((1.0 - (r_s - 1.0) / np.maximum(nc_s - 1.0, 1.0)).mean()),
            "AURC_@10_margin": compute_aurc_metrics(conf_d["fl_moe"]["margin"][qm], r_s)["AURC_@10"],
            "AURC_MRR_margin": compute_aurc_metrics(conf_d["fl_moe"]["margin"][qm], r_s)["AURC_MRR"],
        }

    # Router profiling by degree & relation
    deg_buckets = [("deg=0", q_deg_all == 0), ("deg=1-2", (q_deg_all >= 1) & (q_deg_all <= 2)),
                   ("deg=3-10", (q_deg_all >= 3) & (q_deg_all <= 10)), ("deg=11-50", (q_deg_all >= 11) & (q_deg_all <= 50)),
                   ("deg>50", q_deg_all > 50)]
    router_by_deg = {}
    for bname, mask in deg_buckets:
        if mask.any():
            router_by_deg[bname] = {
                "n": int(mask.sum()),
                "pi_ind_mean": float(pi_all[mask, 0].mean()),
                "pi_ind_std": float(pi_all[mask, 0].std()),
                "pi_rot_mean": float(pi_all[mask, 1].mean()),
            }

    router_by_rel = {}
    per_rel_perf = {}
    for r_id in range(R):
        r_name = str(id2rel.get(r_id, f"rel_{r_id}"))
        m_fwd = q_rel_all == r_id
        m_inv = q_rel_all == (r_id + R)
        m_both = m_fwd | m_inv
        if m_fwd.any():
            router_by_rel[f"{r_name} (fwd)"] = {"n": int(m_fwd.sum()), "pi_ind": float(pi_all[m_fwd, 0].mean()), "pi_rot": float(pi_all[m_fwd, 1].mean())}
        if m_inv.any():
            router_by_rel[f"{r_name} (inv)"] = {"n": int(m_inv.sum()), "pi_ind": float(pi_all[m_inv, 0].mean()), "pi_rot": float(pi_all[m_inv, 1].mean())}
        if m_both.any():
            per_rel_perf[r_name] = {"n": int(m_both.sum())}
            for vname in variants:
                rv = ranks_d[vname][m_both]
                ncv = n_cand[m_both]
                per_rel_perf[r_name][vname] = {
                    "MRR": float((1.0 / rv).mean()),
                    "H@10": float((rv <= 10).mean()),
                    "AUC_rank": float((1.0 - (rv - 1.0) / np.maximum(ncv - 1.0, 1.0)).mean()),
                }

    # Path-4Ch learned weights
    w_path = model.path_scorer.channel_weights.detach().cpu().numpy()
    scales_path = torch.exp(model.path_scorer.log_scale.clamp(0.0, 8.5)).detach().cpu().numpy().reshape(-1)
    ch_names = ("aa2", "ppr", "collab", "txthom")
    path_weights = {
        "mean_weights": {ch_names[i]: float(w_path[:, i].mean()) for i in range(4)},
        "scales": {ch_names[i]: float(scales_path[i]) for i in range(4)},
        "per_rel": {
            f"{id2rel.get(rr % R, rr)} ({'inv' if rr >= R else 'fwd'})": {ch_names[i]: float(w_path[rr, i]) for i in range(4)}
            for rr in range(2 * R)
        },
    }

    # Blend sweep summary
    blend_sweep = []
    for bl in blends:
        rv = sweep_valid[bl]
        rt = sweep_test[bl]
        aurc_t = compute_aurc_metrics(sweep_test_margin[bl], rt)
        blend_sweep.append({
            "blend": float(bl),
            "valid_mrr": float((1.0 / rv).mean()),
            "test_mrr": float((1.0 / rt).mean()),
            "test_h10": float((rt <= 10).mean()),
            "test_auc_rank": float((1.0 - (rt - 1.0) / np.maximum(n_cand - 1.0, 1.0)).mean()),
            "test_aurc_10": aurc_t["AURC_@10"],
            "test_aurc_mrr": aurc_t["AURC_MRR"],
        })

    return {
        "ckpt": str(ckpt_path),
        "data": ds,
        "encoder": args["encoder"],
        "seed": int(args["seed"]),
        "chosen_blend": blend,
        "variants": variant_res,
        "slices_fl_moe": slice_res,
        "router_by_deg": router_by_deg,
        "router_by_rel": router_by_rel,
        "per_rel_perf": per_rel_perf,
        "path_weights": path_weights,
        "blend_sweep": blend_sweep,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpts", nargs="+", required=True)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    dev = torch.device(f"cuda:{args.gpu}" if args.gpu >= 0 and torch.cuda.is_available() else "cpu")
    results = []
    for cp in args.ckpts:
        print(f"\n[Evaluating] {cp}", flush=True)
        res = evaluate_flmoe_checkpoint(Path(cp), dev, batch_size=args.batch_size)
        results.append(res)
        for v in ("sem_complex", "rotate", "path_4ch", "neural_moe", "fl_moe"):
            vr = res["variants"][v]
            au_m = vr["aurc"]["margin"]
            au_msp = vr["aurc"]["msp"]
            print(
                f"  {v:12s} | MRR={vr['MRR']:.4f} H@10={vr['H@10']:.4f} "
                f"AUC_rank={vr['AUC_rank']:.5f} ROC-AUC={vr['roc_auc']:.4f} PR-AUC(1:1)={vr['pr_auc_1v1']:.4f} | "
                f"AURC@10(margin)={au_m['AURC_@10']:.4f} (E={au_m['E-AURC_@10']:.4f}) "
                f"AURC_MRR(margin)={au_m['AURC_MRR']:.4f} | AURC@10(msp)={au_msp['AURC_@10']:.4f}",
                flush=True,
            )

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print(f"\n[Saved] {out_p}", flush=True)


if __name__ == "__main__":
    main()
