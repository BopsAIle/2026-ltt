"""Evaluate KLaR (all 4 KGs) and original FuseLinker (B0_orig_poincare_pubmedbert, 3 KGs)
on the exact shared N_cand=100 candidate sets.

Runs cleanly on CPU (or CUDA) without interfering with GPU jobs.
Run with: FuseLinker2026/.venv/bin/python baselines_llm/eval_klar_and_fl_orig.py --device cpu
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from argparse import Namespace
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "klar")):
    if p not in sys.path:
        sys.path.insert(0, p)

from baselines_llm.common import (  # noqa: E402
    DATASETS,
    RESULTS_DIR,
    compute_ranking_metrics,
    load_candidate_set,
)
from fuselinker_plus import data as fdata  # noqa: E402
from fuselinker_plus.train import EvalContext, build_model, embed_all  # noqa: E402
from klar.model.klar_net import KLaRLightningModule  # noqa: E402

KLAR_CKPTS = {
    "kegg50k": ROOT / "baselines_llm/cache/klar/kegg50k_best_model.pt",
    "hetionet_aligned": ROOT / "baselines_llm/cache/klar/hetionet_aligned_best_model.pt",
    "suppkg_v1": ROOT / "baselines_llm/cache/klar/suppkg_v1_best_model.pt",
    "primekg": ROOT / "baselines_llm/cache/klar/primekg_best_model.pt",
}

FL_ORIG_CKPTS = {
    "kegg50k": ROOT / "baselines_llm/cache/fuselinker_orig/kegg50k_best.pt",
    "hetionet_aligned": ROOT / "baselines_llm/cache/fuselinker_orig/hetionet_aligned_best.pt",
    "suppkg_v1": ROOT / "baselines_llm/cache/fuselinker_orig/suppkg_v1_best.pt",
}


@torch.no_grad()
def eval_klar_one(ds: str, device: torch.device) -> tuple[dict, np.ndarray]:
    t0 = time.time()
    ckpt_p = KLAR_CKPTS[ds]
    sd = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    if isinstance(sd, dict) and "state_dict" in sd:
        sd = sd["state_dict"]

    kg = fdata.load_kg(ds)
    N, R = int(kg.num_nodes), int(kg.num_rels)
    text_emb = sd["text_emb"].float()
    d_s = int(sd["rgnn.entity_init.weight"].shape[1])
    d = int(sd["fusion.gate.weight"].shape[0])
    num_experts = int(sd["decoder.expert_rel_emb"].shape[0])
    layer_idxs = {int(m.group(1)) for k in sd.keys() if (m := re.match(r"rgnn\.layers\.(\d+)\.", k))}
    num_layers = max(layer_idxs) + 1

    train_t = torch.as_tensor(np.asarray(kg.train_data, dtype=np.int64), dtype=torch.long)
    # Build dummy all_true (not used for candidate-restricted scoring)
    all_t = train_t[:1]

    model = KLaRLightningModule(
        num_entities=N,
        num_relations=R,
        text_embeddings=text_emb,
        train_triples=train_t,
        all_true_triples=all_t,
        d_s=d_s,
        d=d,
        num_rgnn_layers=num_layers,
        num_experts=num_experts,
        top_k=4,
    )
    missing, unexpected = model.load_state_dict(sd, strict=False)
    assert model.edge_src.numel() == len(train_t) * 2, (
        f"Edge count mismatch for {ds}: ckpt={model.edge_src.numel()} vs 2*train={len(train_t)*2}"
    )

    model = model.to(device).eval()
    z_all, _, _ = model.compute_entity_representations()
    z_norm = model.decoder.in_norm(z_all)  # [N, d]

    cset = load_candidate_set(ds)
    triples = cset["triples"]
    cands = cset["candidates"]
    gt_pos = cset["gt_pos"]
    Q, K = cands.shape

    scores = np.empty((Q, K), dtype=np.float32)
    bs = 256
    for s in range(0, Q, bs):
        e = min(s + bs, Q)
        h_t = torch.as_tensor(triples[s:e, 0], dtype=torch.long, device=device)
        r_t = torch.as_tensor(triples[s:e, 1], dtype=torch.long, device=device)
        c_t = torch.as_tensor(cands[s:e], dtype=torch.long, device=device)

        z_h = z_norm[h_t]  # [B, d]
        hr_vec, _, _ = model.decoder.EffectiveRelation(z_h, r_t, compute_aux_loss=False)  # [B, d]
        z_c = z_norm[c_t]  # [B, K, d]
        sc = torch.einsum("bd,bkd->bk", hr_vec, z_c)
        scores[s:e] = sc.cpu().numpy()

    m = compute_ranking_metrics(scores, gt_pos)
    ranks = m.pop("ranks")
    m.update({
        "dataset": ds,
        "model": "KLaR (PubMedBERT, s42)",
        "d_s": d_s,
        "d": d,
        "num_layers": num_layers,
        "num_experts": num_experts,
        "missing_keys": len(missing),
        "unexpected_keys": len(unexpected),
        "elapsed_sec": round(time.time() - t0, 2),
    })
    return m, ranks


@torch.no_grad()
def eval_fl_orig_one(ds: str, device: torch.device) -> tuple[dict, np.ndarray]:
    t0 = time.time()
    ckpt_p = FL_ORIG_CKPTS[ds]
    ckpt = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    a = Namespace(**ckpt["args"])
    kg = fdata.load_kg(ds)
    N = int(kg.num_nodes)

    # Load exact embeddings that B0_orig_poincare_pubmedbert used
    text_emb = np.load(Path(kg.data_dir) / "pubmedbert_pretrained_embeddings_768.npy").astype(np.float32)
    poinc_emb = np.load(Path(kg.data_dir) / "poincare_embeddings.npy").astype(np.float32)

    # Override use_cuda flag inside original model constructor to match requested device
    model = build_model(a, kg, poinc_emb, text_emb)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model = model.to(device).eval()

    ctx = EvalContext(kg, device, need_ppr=False, need_compact=False)
    emb, _, _ = embed_all(model, a, ctx, device, N)  # [N, d]
    w_rel = model.w_relation if hasattr(model, "w_relation") else model.relation_weights  # [R, d]

    cset = load_candidate_set(ds)
    triples = cset["triples"]
    cands = cset["candidates"]
    gt_pos = cset["gt_pos"]
    Q, K = cands.shape

    scores = np.empty((Q, K), dtype=np.float32)
    bs = 256
    for s in range(0, Q, bs):
        e = min(s + bs, Q)
        h_t = torch.as_tensor(triples[s:e, 0], dtype=torch.long, device=device)
        r_t = torch.as_tensor(triples[s:e, 1], dtype=torch.long, device=device)
        c_t = torch.as_tensor(cands[s:e], dtype=torch.long, device=device)

        hr = emb[h_t] * w_rel[r_t]  # [B, d]
        ec = emb[c_t]               # [B, K, d]
        sc = torch.einsum("bd,bkd->bk", hr, ec)
        scores[s:e] = sc.cpu().numpy()

    m = compute_ranking_metrics(scores, gt_pos)
    ranks = m.pop("ranks")
    m.update({
        "dataset": ds,
        "model": "FuseLinker (orig, PubMedBERT, s42)",
        "valid_mrr_ckpt": round(float(ckpt.get("valid_mrr", -1.0)), 4),
        "elapsed_sec": round(time.time() - t0, 2),
    })
    return m, ranks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--skip_klar", action="store_true")
    ap.add_argument("--skip_fl_orig", action="store_true")
    args = ap.parse_args()

    device = torch.device(args.device)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    if not args.skip_klar:
        klar_res = {}
        for ds in DATASETS:
            if not KLAR_CKPTS[ds].exists():
                print(f"[WARN] Missing KLaR ckpt for {ds}: {KLAR_CKPTS[ds]}", flush=True)
                continue
            res, ranks = eval_klar_one(ds, device)
            klar_res[ds] = res
            np.save(RESULTS_DIR / f"klar_{ds}_ranks.npy", ranks)
            print(
                f"[KLaR      ] {ds:18s} | MRR={res['MRR']:.4f} H@1={res['Hits@1']:.4f} "
                f"H@3={res['Hits@3']:.4f} H@10={res['Hits@10']:.4f} MR={res['MR']:.2f} "
                f"(miss={res['missing_keys']}, {res['elapsed_sec']}s)",
                flush=True,
            )
        (RESULTS_DIR / "results_klar.json").write_text(json.dumps(klar_res, indent=2), encoding="utf-8")

    if not args.skip_fl_orig:
        fl_res = {}
        for ds in ("kegg50k", "hetionet_aligned", "suppkg_v1"):
            if not FL_ORIG_CKPTS[ds].exists():
                print(f"[WARN] Missing FuseLinker orig ckpt for {ds}: {FL_ORIG_CKPTS[ds]}", flush=True)
                continue
            res, ranks = eval_fl_orig_one(ds, device)
            fl_res[ds] = res
            np.save(RESULTS_DIR / f"fl_orig_{ds}_ranks.npy", ranks)
            print(
                f"[FuseLinker] {ds:18s} | MRR={res['MRR']:.4f} H@1={res['Hits@1']:.4f} "
                f"H@3={res['Hits@3']:.4f} H@10={res['Hits@10']:.4f} MR={res['MR']:.2f} "
                f"(val_ckpt={res['valid_mrr_ckpt']}, {res['elapsed_sec']}s)",
                flush=True,
            )
        (RESULTS_DIR / "results_fl_orig.json").write_text(json.dumps(fl_res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
