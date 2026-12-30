#!/usr/bin/env python3
"""Paired Statistical Significance Tests (Paired Bootstrap + Wilcoxon) on 3-seed ranks (P4.3)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ("kegg50k", "hetionet_aligned", "suppkg_v1", "primekg")
SEEDS = (42, 43, 44)


def load_mean_rr(patterns: list[Path]) -> tuple[np.ndarray | None, int]:
    arrs = []
    for p in patterns:
        if p.exists():
            arrs.append(1.0 / np.load(p)["ranks"].astype(np.float64))
    if not arrs:
        return None, 0
    L = len(arrs[0])
    arrs = [a for a in arrs if len(a) == L]
    return np.mean(arrs, axis=0), len(arrs)


def find_model_rr(ds: str, model: str) -> tuple[np.ndarray | None, int]:
    if model == "PrismLink-Lite":
        for tag in ("_a100_2l_ep4_full", "_cs", "_a100_full"):
            rr, n = load_mean_rr([ROOT / f"prismlink_lite/out/ranks/{ds}__FuseLinkerV2_pubmedbert__s{s}{tag}.npz" for s in SEEDS])
            if rr is not None:
                return rr, n
    elif model == "PrismLink":
        for tag in ("_a100_2l_ep4_full", "_a100_full", "_v2_best"):
            rr, n = load_mean_rr([ROOT / f"fuselinker_v2/out/ranks/{ds}__FuseLinkerV2_pubmedbert__s{s}{tag}.npz" for s in SEEDS])
            if rr is not None:
                return rr, n
    elif model == "PrismLink-no1B":
        for tag in ("_a100_2l_ep4_abl_no1b", "_a100_abl_no1b"):
            rr, n = load_mean_rr([ROOT / f"fuselinker_v2/out/ranks/{ds}__FuseLinkerV2_pubmedbert__s{s}{tag}.npz" for s in SEEDS])
            if rr is not None:
                return rr, n
    elif model == "FL-MoE":
        for tag in ("_a100_2l_ep4_full", "_a100_full", "_v4"):
            rr, n = load_mean_rr([ROOT / f"fuselinker_moe/out/ranks/{ds}__FLMoE_pubmedbert__s{s}{tag}.npz" for s in SEEDS])
            if rr is not None:
                return rr, n
    elif model == "RED-GNN":
        rr, n = load_mean_rr([ROOT / f"baselines_kge/out/ranks/{ds}__REDGNN__s{s}_a100_p14.npz" for s in SEEDS])
        return rr, n
    else:
        # Best matching KGE baseline rank file for this dataset & model
        rdir = ROOT / "baselines_kge" / "out" / "ranks"
        if rdir.exists():
            cands = sorted(rdir.glob(f"{ds}__{model}__s42*.npz"))
            if cands:
                suffix = cands[-1].name.split("__s42", 1)[1]
                rr, n = load_mean_rr([rdir / f"{ds}__{model}__s{s}{suffix}" for s in SEEDS])
                return rr, n
    return None, 0


def paired_test(rr_a: np.ndarray, rr_b: np.ndarray, n_boot: int = 10000, seed: int = 0) -> dict:
    diff = rr_a - rr_b
    delta = float(diff.mean())
    rng = np.random.default_rng(seed)
    n = len(diff)
    # Chunked bootstrap so PrimeKG (810k queries) uses bounded RAM
    boot_means = np.empty(n_boot, dtype=np.float64)
    chunk = 200
    for s in range(0, n_boot, chunk):
        m = min(chunk, n_boot - s)
        idx = rng.integers(0, n, size=(m, n))
        boot_means[s : s + m] = diff[idx].mean(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    nz = diff[diff != 0.0]
    p_wilc = float(wilcoxon(nz).pvalue) if len(nz) > 0 else 1.0
    p_boot = float(2.0 * min((boot_means <= 0).mean(), (boot_means >= 0).mean()))
    return {
        "n_queries": int(n),
        "mrr_a": float(rr_a.mean()),
        "mrr_b": float(rr_b.mean()),
        "delta": delta,
        "ci95_lo": float(lo),
        "ci95_hi": float(hi),
        "p_wilcoxon": p_wilc,
        "p_boot_2s": p_boot,
        "wins_a": int((diff > 0).sum()),
        "wins_b": int((diff < 0).sum()),
    }


def main() -> None:
    pairs = [
        ("PrismLink-Lite", "FL-MoE"),
        ("PrismLink-Lite", "PrismLink"),
        ("PrismLink-Lite", "PrismLink-no1B"),
        ("FL-MoE", "PrismLink"),
        ("FL-MoE", "RotatE"),
        ("FL-MoE", "ComplEx"),
        ("FL-MoE", "RGCN"),
        ("PrismLink-Lite", "RED-GNN"),
        ("FL-MoE", "RED-GNN"),
    ]
    report: dict = {}
    lines = [
        "# Paired Statistical Significance Tests on 3-Seed Ranks (P4.3)",
        "",
        "| Dataset | Model A | Model B | MRR A | MRR B | Delta | 95% Bootstrap CI | Wilcoxon p |",
        "|---|---|---|---:|---:|---:|---|---:|",
    ]
    for ds in DATASETS:
        report[ds] = []
        cache: dict[str, tuple[np.ndarray | None, int]] = {}
        for a, b in pairs:
            if a not in cache:
                cache[a] = find_model_rr(ds, a)
            if b not in cache:
                cache[b] = find_model_rr(ds, b)
            rr_a, na = cache[a]
            rr_b, nb = cache[b]
            if rr_a is None or rr_b is None or len(rr_a) != len(rr_b):
                continue
            res = paired_test(rr_a, rr_b)
            entry = {"model_a": a, "model_b": b, "n_seeds_a": na, "n_seeds_b": nb, **res}
            report[ds].append(entry)
            lines.append(
                f"| {ds} | {a} ({na}) | {b} ({nb}) | {res['mrr_a']:.4f} | {res['mrr_b']:.4f} | "
                f"{res['delta']:+.4f} | [{res['ci95_lo']:+.4f}, {res['ci95_hi']:+.4f}] | {res['p_wilcoxon']:.2e} |"
            )

    out_dir = ROOT / "prismlink_lite" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "paired_stat_tests_a100.json").write_text(json.dumps(report, indent=2))
    md = "\n".join(lines) + "\n"
    (out_dir / "paired_stat_tests_a100.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
