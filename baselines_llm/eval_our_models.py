"""Evaluate FuseLinker-MoE and PrismLink-Lite on the EXACT shared N_cand=100 candidate sets.

Run with FuseLinker2026/.venv/bin/python.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from baselines_llm.common import (  # noqa: E402
    DATASETS,
    RESULTS_DIR,
    compute_ranking_metrics,
    load_candidate_set,
)
from fuselinker_moe.eval_auc_aurc import load_flmoe_from_ckpt  # noqa: E402
from prismlink_lite.eval_auc_aurc import load_lite_checkpoint  # noqa: E402


FLMOE_CKPT_MAP = {
    "kegg50k": ROOT / "fuselinker_moe/out/ckpts_v4/kegg50k_pubmedbert_s42.pt",
    "hetionet_aligned": ROOT / "fuselinker_moe/out/ckpts_v4/hetionet_pubmedbert_s42.pt",
    "suppkg_v1": ROOT / "fuselinker_moe/out/ckpts_v4/suppkg_pubmedbert_s42.pt",
    "primekg": ROOT / "fuselinker_moe/out/ckpts_v4/primekg_pubmedbert_s42.pt",
}

LITE_CKPT_MAP = {
    "kegg50k": ROOT / "prismlink_lite/runs/kegg50k/pubmedbert_s42_cs/best.pt",
    "hetionet_aligned": ROOT / "prismlink_lite/runs/hetionet_aligned/pubmedbert_s42_cs/best.pt",
    "suppkg_v1": ROOT / "prismlink_lite/runs/suppkg_v1/pubmedbert_s42_cs/best.pt",
    "primekg": ROOT / "prismlink_lite/runs/primekg/pubmedbert_s42_cs/best.pt",
}


@torch.no_grad()
def eval_flmoe_on_candidates(ds: str, device: torch.device, batch_size: int = 128) -> dict:
    ckpt_p = FLMOE_CKPT_MAP[ds]
    t0 = time.time()
    model, kg, ckpt, blend = load_flmoe_from_ckpt(ckpt_p, device)
    cset = load_candidate_set(ds)
    triples = cset["triples"]
    cands = cset["candidates"]
    gt_pos = cset["gt_pos"]
    Q, K = cands.shape

    ctx = model.prepare(drop_edge=0.0)
    scores = np.empty((Q, K), dtype=np.float32)

    for s in range(0, Q, batch_size):
        e = min(s + batch_size, Q)
        h_t = torch.as_tensor(triples[s:e, 0], dtype=torch.long, device=device)
        r_t = torch.as_tensor(triples[s:e, 1], dtype=torch.long, device=device)
        cand_t = torch.as_tensor(cands[s:e], dtype=torch.long, device=device)

        s_ind, s_rot, pi = model.score_experts(h_t, r_t, ctx)
        s_neural = 2.0 * (pi[:, 0:1] * s_ind + pi[:, 1:2] * s_rot)
        s_path = model.path_scorer(model.path_engine, h_t, r_t).float()
        s_full = (s_neural + blend * s_path).float()

        cand_scores = s_full.gather(1, cand_t)
        scores[s:e] = cand_scores.cpu().numpy()

    m = compute_ranking_metrics(scores, gt_pos)
    ranks = m.pop("ranks")
    m["dataset"] = ds
    m["model"] = "FuseLinker-MoE (PubMedBERT, s42)"
    m["checkpoint"] = str(ckpt_p.relative_to(ROOT))
    m["elapsed_sec"] = round(time.time() - t0, 2)

    del model, ctx
    torch.cuda.empty_cache()
    return m, ranks


@torch.no_grad()
def eval_lite_on_candidates(ds: str, device: torch.device, batch_size: int = 128) -> dict:
    ckpt_p = LITE_CKPT_MAP[ds]
    t0 = time.time()
    model, kg, blend = load_lite_checkpoint(ckpt_p, device)
    cset = load_candidate_set(ds)
    triples = cset["triples"]
    cands = cset["candidates"]
    gt_pos = cset["gt_pos"]
    Q, K = cands.shape

    ctx = model.prepare(drop_edge=0.0)
    model.set_pairwise_active(False)
    scores = np.empty((Q, K), dtype=np.float32)

    for s in range(0, Q, batch_size):
        e = min(s + batch_size, Q)
        h_t = torch.as_tensor(triples[s:e, 0], dtype=torch.long, device=device)
        r_t = torch.as_tensor(triples[s:e, 1], dtype=torch.long, device=device)
        cand_t = torch.as_tensor(cands[s:e], dtype=torch.long, device=device)

        s_dec = model.score_all(h_t, r_t, ctx).float()
        s_str = model.pairwise_scorer(model.struct_engine, h_t, r_t).float()
        s_full = s_dec + blend * s_str

        cand_scores = s_full.gather(1, cand_t)
        scores[s:e] = cand_scores.cpu().numpy()

    m = compute_ranking_metrics(scores, gt_pos)
    ranks = m.pop("ranks")
    m["dataset"] = ds
    m["model"] = "PrismLink-Lite (PubMedBERT, s42)"
    m["checkpoint"] = str(ckpt_p.relative_to(ROOT))
    m["elapsed_sec"] = round(time.time() - t0, 2)

    del model, ctx
    torch.cuda.empty_cache()
    return m, ranks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default=",".join(DATASETS))
    ap.add_argument("--models", default="flmoe,lite")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ds_list = [x.strip() for x in args.datasets.split(",") if x.strip()]
    m_list = [x.strip() for x in args.models.split(",") if x.strip()]

    for mname in m_list:
        out_all = {}
        for ds in ds_list:
            if mname == "flmoe":
                res, ranks = eval_flmoe_on_candidates(ds, device)
            elif mname == "lite":
                res, ranks = eval_lite_on_candidates(ds, device)
            else:
                raise ValueError(mname)
            out_all[ds] = res
            np.save(RESULTS_DIR / f"{mname}_{ds}_ranks.npy", ranks)
            print(
                f"[{mname:6s}] {ds:18s} | MRR={res['MRR']:.4f} H@1={res['Hits@1']:.4f} "
                f"H@3={res['Hits@3']:.4f} H@10={res['Hits@10']:.4f} MR={res['MR']:.2f} ({res['elapsed_sec']}s)"
            )
        (RESULTS_DIR / f"results_{mname}.json").write_text(json.dumps(out_all, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

