"""Fast evaluation of probability-calibrated ROC-AUC/PR-AUC (1:1 & 1:100) + Hetionet cold-answer path diagnostic."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fuselinker_plus.evaluate import _known_index  # noqa: E402
from fuselinker_v2.evaluate import FilterIndex, detailed_slice_report  # noqa: E402
from fuselinker_moe.eval_auc_aurc import fast_roc_pr_auc, load_flmoe_from_ckpt  # noqa: E402


@torch.no_grad()
def eval_prob_roc_and_cold_diag(ckpt_path: Path, device: torch.device, batch_size: int = 128, neg_k: int = 100) -> dict:
    model, kg, ckpt, blend = load_flmoe_from_ckpt(ckpt_path, device)
    N, R = kg.num_nodes, kg.num_rels
    args = ckpt["args"]
    ds = args["data"]
    test_triples = kg.test_data
    f_test = FilterIndex(test_triples, kg.total_data)

    tails_map, heads_map = _known_index(kg.total_data)
    rng = np.random.default_rng(0)
    uniq_nodes = np.unique(test_triples[:, [0, 2]])
    E = len(test_triples)
    Q = 2 * E

    variants = ("fl_moe", "neural_moe", "sem_complex", "rotate", "path_4ch")
    pos_prob = {v: np.empty(Q, dtype=np.float64) for v in variants}
    neg_prob = {v: np.empty((Q, neg_k), dtype=np.float32) for v in variants}
    pos_raw = {v: np.empty(Q, dtype=np.float64) for v in variants}
    neg_raw = {v: np.empty((Q, neg_k), dtype=np.float32) for v in variants}

    # Cold-answer path diagnostic on Hetionet
    is_het = ds == "hetionet_aligned"
    ranks_base = np.empty(Q, dtype=np.float64) if is_het else None
    ranks_cold_nopath = np.empty(Q, dtype=np.float64) if is_het else None
    ranks_cold_boost = np.empty(Q, dtype=np.float64) if is_het else None
    cold_mask_nodes = (model.has_deg.view(-1) == 0)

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

            # Sample filtered negatives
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

            rows_f, cols_f = f_test.rows_cols(q0, q0 + B)
            rf = rows_f.to(device) if len(rows_f) else None
            cf = cols_f.to(device) if len(rows_f) else None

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
                pos_raw[vname][q0 : q0 + B] = tgt.squeeze(1).cpu().numpy()
                neg_raw[vname][q0 : q0 + B] = sc.gather(1, cands_t).cpu().numpy()
                if rf is not None:
                    sc[rf, cf] = float("-inf")
                probs = torch.softmax(sc, dim=1)
                pos_prob[vname][q0 : q0 + B] = probs.gather(1, ans.view(-1, 1)).squeeze(1).cpu().numpy()
                neg_prob[vname][q0 : q0 + B] = probs.gather(1, cands_t).cpu().numpy()

            if is_het:
                # Diagnostic: neutralize path bonus on seen vs cold candidates by replacing cold s_path with mean seen s_path
                def _ranks(sc_in):
                    sc_x = sc_in.clone()
                    tgt_x = sc_x.gather(1, ans.view(-1, 1)).clone()
                    if rf is not None:
                        sc_x[rf, cf] = float("-inf")
                    gt_x = (sc_x > tgt_x).sum(1).double()
                    eq_x = (sc_x == tgt_x).sum(1).double() - 1.0
                    return (1.0 + gt_x + 0.5 * eq_x).cpu().numpy()

                ranks_base[q0 : q0 + B] = _ranks(s_full)
                # Variant 1: drop path score only for queries? No: impute cold candidates' structural score with query-mean path score
                # (only when candidate has deg=0 so it isn't penalized for having 0 structural paths)
                seen_mean_path = s_path[:, ~cold_mask_nodes].mean(dim=1, keepdim=True)
                s_path_imputed = torch.where(cold_mask_nodes.unsqueeze(0), torch.maximum(s_path, seen_mean_path), s_path)
                ranks_cold_nopath[q0 : q0 + B] = _ranks(s_neural + blend * s_path_imputed)
                # Variant 2: cold-aware zero-mean centering of path score on seen nodes before adding
                s_path_centered = s_path - torch.where(cold_mask_nodes.unsqueeze(0), torch.zeros_like(s_path), seen_mean_path)
                ranks_cold_boost[q0 : q0 + B] = _ranks(s_neural + blend * s_path_centered)

    out = {"ckpt": str(ckpt_path), "data": ds, "seed": int(args["seed"]), "variants": {}}
    for vname in variants:
        rp_raw = fast_roc_pr_auc(pos_raw[vname], neg_raw[vname])
        rp_prob = fast_roc_pr_auc(pos_prob[vname], neg_prob[vname])
        out["variants"][vname] = {
            "raw_roc_auc": rp_raw["roc_auc"],
            "raw_pr_auc_1v1": rp_raw["pr_auc_1v1"],
            "raw_pr_auc_1v100": rp_raw["pr_auc_1v100"],
            "prob_roc_auc": rp_prob["roc_auc"],
            "prob_pr_auc_1v1": rp_prob["pr_auc_1v1"],
            "prob_pr_auc_1v100": rp_prob["pr_auc_1v100"],
            "prob_fpr_grid": rp_prob["fpr_grid"],
            "prob_tpr_grid": rp_prob["tpr_grid"],
        }

    if is_het:
        def _extract(rk):
            rep = detailed_slice_report(rk, test_triples, kg.train_degree)
            c4 = next(r for r in rep["rows"] if r["slice"] == "c4_overall")["MRR"]
            c2 = next(r for r in rep["rows"] if r["slice"] == "c2_one_seen")["MRR"]
            c2q = rep["directional_c2"]["c2_query_unseen"]["MRR"]
            c2a = rep["directional_c2"]["c2_answer_unseen"]["MRR"]
            return {"c4": c4, "c2": c2, "c2q": c2q, "c2a": c2a}

        out["cold_path_diag"] = {
            "base": _extract(ranks_base),
            "imputed_cold_mean": _extract(ranks_cold_nopath),
            "centered_seen_mean": _extract(ranks_cold_boost),
        }
    return out


def main():
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    ckpts = [
        ROOT / "fuselinker_moe/out/ckpts/kegg50k_pubmedbert_s42.pt",
        ROOT / "fuselinker_moe/out/ckpts/kegg50k_pubmedbert_s43.pt",
        ROOT / "fuselinker_moe/out/ckpts/kegg50k_pubmedbert_s44.pt",
        ROOT / "fuselinker_moe/out/ckpts/hetionet_pubmedbert_s42.pt",
        ROOT / "fuselinker_moe/out/ckpts/hetionet_pubmedbert_s43.pt",
        ROOT / "fuselinker_moe/out/ckpts/hetionet_pubmedbert_s44.pt",
        ROOT / "fuselinker_moe/out/ckpts/suppkg_pubmedbert_s42.pt",
        ROOT / "fuselinker_moe/out/ckpts/suppkg_pubmedbert_s43.pt",
        ROOT / "fuselinker_moe/out/ckpts/suppkg_pubmedbert_s44.pt",
    ]
    res = [eval_prob_roc_and_cold_diag(c, dev) for c in ckpts if c.exists()]
    out_p = ROOT / "fuselinker_moe/results/prob_auc_and_diag.json"
    out_p.write_text(json.dumps(res, indent=2, ensure_ascii=False))
    for ds in ("kegg50k", "hetionet_aligned", "suppkg_v1"):
        sub = [r for r in res if r["data"] == ds]
        if not sub:
            continue
        print(f"\n=== {ds} (3-seed mean) Probability-Calibrated ROC/PR-AUC ===")
        for v in ("sem_complex", "rotate", "path_4ch", "neural_moe", "fl_moe"):
            r_raw = np.mean([x["variants"][v]["raw_roc_auc"] for x in sub])
            p_raw1 = np.mean([x["variants"][v]["raw_pr_auc_1v1"] for x in sub])
            r_prb = np.mean([x["variants"][v]["prob_roc_auc"] for x in sub])
            p_prb1 = np.mean([x["variants"][v]["prob_pr_auc_1v1"] for x in sub])
            p_prb100 = np.mean([x["variants"][v]["prob_pr_auc_1v100"] for x in sub])
            print(f"  {v:12s} | raw ROC={r_raw:.4f} PR1:1={p_raw1:.4f} | prob ROC={r_prb:.4f} PR1:1={p_prb1:.4f} PR1:100={p_prb100:.4f}")
        if "cold_path_diag" in sub[0]:
            print("  --- Hetionet Cold-Answer Path Diagnostic (3-seed mean) ---")
            for k in ("base", "imputed_cold_mean", "centered_seen_mean"):
                c4 = np.mean([x["cold_path_diag"][k]["c4"] for x in sub])
                c2 = np.mean([x["cold_path_diag"][k]["c2"] for x in sub])
                c2q = np.mean([x["cold_path_diag"][k]["c2q"] for x in sub])
                c2a = np.mean([x["cold_path_diag"][k]["c2a"] for x in sub])
                print(f"    {k:20s}: c4={c4:.4f} | c2={c2:.4f} (c2q={c2q:.4f}, c2a={c2a:.4f})")


if __name__ == "__main__":
    main()
