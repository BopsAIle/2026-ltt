"""Compute exact Filtered Rank AUC across all 10 KGE/GNN baselines and FL-MoE."""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fuselinker_plus import data as fdata  # noqa: E402
from fuselinker_plus.evaluate import slice_masks  # noqa: E402
from fuselinker_v2.evaluate import FilterIndex  # noqa: E402

OUT_KGE = ROOT / "baselines_kge" / "out"
RANKS_DIR = OUT_KGE / "ranks"
RESULTS_JSON = ROOT / "fuselinker_moe" / "results" / "rank_auc_all_models.json"


def compute_rank_auc_from_ranks(ranks: np.ndarray, n_cand: np.ndarray) -> float:
    """Exact per-query probability of ranking true entity above a random unfiltered negative."""
    auc_q = 1.0 - (ranks - 1.0) / np.maximum(n_cand - 1.0, 1.0)
    return float(auc_q.mean())


def main():
    datasets = ["kegg50k", "hetionet_aligned", "suppkg_v1", "primekg"]
    n_cand_map = {}
    masks_map = {}

    for ds in datasets:
        kg = fdata.load_kg(ds)
        test = kg.test_data
        if ds == "primekg":
            test = test[np.random.RandomState(42).choice(len(test), 50000, replace=False)]
        fidx = FilterIndex(test, kg.total_data)
        n_cand = kg.num_nodes - np.diff(fidx.offs)
        n_cand_map[ds] = n_cand.astype(np.float64)
        sm = slice_masks(test, kg.train_degree > 0)
        masks_map[ds] = {k: np.concatenate([m, m]) for k, m in sm.items()}
        print(f"[Data] {ds}: N={kg.num_nodes}, Q={len(n_cand)}, mean_cand={n_cand.mean():.1f}")

    # Load all KGE runs
    runs = []
    for p in sorted(OUT_KGE.glob("results*.jsonl")):
        for line in p.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("tag") != "smoke":
                runs.append(r)

    by = defaultdict(list)
    for r in runs:
        ds = r["data"]
        if ds == "primekg":
            budget = "1200" if str(r.get("tag", "")).startswith("_b1200") else "full"
            key = (f"{ds}_{budget}", r["model"])
        else:
            key = (ds, r["model"])
        by[key].append(r)

    summary = defaultdict(dict)
    for (ds_key, model), rs in sorted(by.items()):
        ds_base = "primekg" if ds_key.startswith("primekg") else ds_key
        grid42 = [r for r in rs if r["seed"] == 42]
        if not grid42:
            continue
        sel = max(grid42, key=lambda r: r["best_valid_mrr"])
        tag = sel["tag"]
        seeds = [sel] + [r for r in rs if r["seed"] in (43, 44) and r["tag"] == tag]

        aucs_c4, aucs_c1, aucs_c2, mrrs_c4 = [], [], [], []
        for r in seeds:
            # Find corresponding rank npz
            npz_path = RANKS_DIR / f"{ds_base}__{model}__s{r['seed']}{tag}.npz"
            if not npz_path.exists():
                continue
            ranks = np.load(npz_path)["ranks"].astype(np.float64)
            nc = n_cand_map[ds_base]
            assert len(ranks) == len(nc), f"Len mismatch {npz_path}: {len(ranks)} vs {len(nc)}"
            aucs_c4.append(compute_rank_auc_from_ranks(ranks, nc))
            m1 = masks_map[ds_base]["c1_train_seen"]
            aucs_c1.append(compute_rank_auc_from_ranks(ranks[m1], nc[m1]))
            m2 = masks_map[ds_base]["c2_one_seen"]
            if m2.any():
                aucs_c2.append(compute_rank_auc_from_ranks(ranks[m2], nc[m2]))
            mrrs_c4.append(float((1.0 / ranks).mean()))

        if aucs_c4:
            summary[ds_key][model] = {
                "tag": tag,
                "n_seeds": len(aucs_c4),
                "mrr_c4": float(np.mean(mrrs_c4)),
                "auc_rank_c4_mean": float(np.mean(aucs_c4)),
                "auc_rank_c4_std": float(np.std(aucs_c4, ddof=1)) if len(aucs_c4) > 1 else 0.0,
                "auc_rank_c1_mean": float(np.mean(aucs_c1)),
                "auc_rank_c2_mean": float(np.mean(aucs_c2)) if aucs_c2 else None,
            }

    # Approximate AUC_rank from FL-MoE mean rank where ranks aren't stored yet, plus exact when evaluated later
    for ds in datasets:
        p = ROOT / "fuselinker_moe" / "results" / f"results_{ds}.jsonl"
        if not p.exists():
            continue
        recs = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
        # Take _v4 for kegg/het/suppkg, _v4_b1200 for primekg
        target_tag = "_v4_b1200" if ds == "primekg" else "_v4"
        by_s = {int(r["seed"]): r for r in recs if r["encoder"] == "pubmedbert" and r["tag"] == target_tag}
        sub = [by_s[s] for s in sorted(by_s)]
        if sub:
            mean_nc = float(n_cand_map[ds].mean())
            mrs = [next(x["MR"] for x in r["test"] if x["slice"] == "c4_overall") for r in sub]
            mrrs = [next(x["MRR"] for x in r["test"] if x["slice"] == "c4_overall") for r in sub]
            # Note: since mean(1 - (r-1)/(Nc-1)) ~ 1 - (MR-1)/(mean(Nc)-1), we mark it approx until exact rank eval
            aucs_approx = [1.0 - (mr - 1.0) / (mean_nc - 1.0) for mr in mrs]
            ds_key = "primekg_1200" if ds == "primekg" else ds
            summary[ds_key]["FL-MoE (approx_from_MR)"] = {
                "n_seeds": len(sub),
                "mrr_c4": float(np.mean(mrrs)),
                "mr_c4": float(np.mean(mrs)),
                "auc_rank_c4_approx": float(np.mean(aucs_approx)),
            }

    RESULTS_JSON.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_JSON.write_text(json.dumps(summary, indent=2, ensure_ascii=False))

    for ds_key in ["kegg50k", "hetionet_aligned", "suppkg_v1", "primekg_1200"]:
        if ds_key not in summary:
            continue
        print(f"\n=== {ds_key} Filtered Rank AUC ===")
        items = sorted(summary[ds_key].items(), key=lambda kv: -kv[1].get("auc_rank_c4_mean", kv[1].get("auc_rank_c4_approx", 0)))
        for m, st in items:
            if "auc_rank_c4_mean" in st:
                c2s = f"c2_AUC={st['auc_rank_c2_mean']:.4f}" if st["auc_rank_c2_mean"] is not None else "c2=-"
                print(f"  {m:22s} | n={st['n_seeds']} | MRR={st['mrr_c4']:.4f} | AUC_rank={st['auc_rank_c4_mean']:.5f}±{st['auc_rank_c4_std']:.5f} | {c2s}")
            else:
                print(f"  {m:22s} | n={st['n_seeds']} | MRR={st['mrr_c4']:.4f} | AUC_rank~={st['auc_rank_c4_approx']:.5f}")


if __name__ == "__main__":
    main()
