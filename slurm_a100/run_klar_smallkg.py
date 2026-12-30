#!/usr/bin/env python3
"""Self-contained KLaR A100 runner for KEGG50k, Hetionet, SuppKG (closes P3.3, P3.4, P4.2, P4.3).

In ONE pass per (dataset, seed), this script:
  1. Trains KLaRLightningModule using the exact `fdata.load_kg(ds)` splits and `rich` text embeddings.
  2. Saves `klar/output/{ds}/KLaR_{enc}_s{seed}_a100/best_model.pt` (for P3.4 Lite CS9/CS10 rivals).
  3. Evaluates BOTH `full` and `sampled-100` protocols (P4.2) and dumps `ranks` `.npz` (P4.3).
  4. Evaluates standardized softmax ROC-AUC / PR-AUC (1:1 & 1:100) / AURC (P3.3).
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
KLAR_DIR = ROOT / "klar"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(KLAR_DIR))
sys.path.insert(0, str(ROOT / "slurm_a100"))

from baselines_kge.run_kge import FilterIndex  # noqa: E402
from eval_softmax_auc_all import eval_softmax_metrics  # noqa: E402
from fuselinker_plus import data as fdata  # noqa: E402
from fuselinker_plus import evaluate as feval  # noqa: E402
from klar.model.klar_net import KLaRLightningModule  # noqa: E402
from klar.scripts.run_primekg import evaluate_klar_slices  # noqa: E402
from train_klar import seed_everything  # noqa: E402


def default_cfg(ds: str) -> dict:
    return {
        "kegg50k": dict(epochs=60, batch_size=1024, eval_every=5, patience=5, lr=2e-3),
        "hetionet_aligned": dict(epochs=20, batch_size=2048, eval_every=2, patience=3, lr=2e-3),
        "suppkg_v1": dict(epochs=30, batch_size=1024, eval_every=3, patience=4, lr=2e-3),
    }[ds]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, choices=["kegg50k", "hetionet_aligned", "suppkg_v1"])
    ap.add_argument("--encoder", default="pubmedbert", choices=["pubmedbert", "bert", "flant5"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--eval_batch_size", type=int, default=512)
    ap.add_argument("--tag", default="_a100")
    args = ap.parse_args()

    cfg = default_cfg(args.data)
    if torch.cuda.is_available():
        torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    kg = fdata.load_kg(args.data)
    known = feval._known_index(kg.total_data)
    gt, _ = fdata.load_graphtext_embedding(kg.data_dir, kg.num_nodes, encoder=args.encoder, version="full", embedding_tag="rich")
    text_emb = torch.as_tensor(gt, dtype=torch.float32)
    train_pt = torch.from_numpy(np.asarray(kg.train_data, dtype=np.int64)).long()

    seed_everything(args.seed)
    out_dir = KLAR_DIR / "output" / args.data
    ckpt_dir = out_dir / f"KLaR_{args.encoder}_s{args.seed}{args.tag}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt = ckpt_dir / "best_model.pt"

    t0 = time.time()
    model = KLaRLightningModule(
        num_entities=kg.num_nodes,
        num_relations=kg.num_rels,
        text_embeddings=text_emb,
        train_triples=train_pt,
        all_true_triples=torch.from_numpy(np.asarray(kg.total_data, dtype=np.int64)).long(),
        d_s=256,
        d=256,
        num_rgnn_layers=2,
        num_experts=64,
        top_k=4,
        num_negatives=128,
        lr=cfg["lr"],
        weight_decay=1e-4,
        dropout=0.1,
    ).to(device)

    train_gpu = train_pt.to(device)
    num_train = len(train_gpu)
    steps_per_ep = (num_train + cfg["batch_size"] - 1) // cfg["batch_size"]
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["epochs"] * steps_per_ep, eta_min=1e-5)

    best_val, best_ep, bad = -1.0, 0, 0
    for ep in range(1, cfg["epochs"] + 1):
        model.train()
        perm = torch.randperm(num_train, device=device)
        losses = []
        for s in range(0, num_train, cfg["batch_size"]):
            b = train_gpu[perm[s : s + cfg["batch_size"]]]
            opt.zero_grad(set_to_none=True)
            loss = model.training_step(b, s)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            losses.append(float(loss.item()))
        if ep % cfg["eval_every"] == 0 or ep == cfg["epochs"]:
            val_rows = evaluate_klar_slices(
                model, kg.valid_data, kg.total_data, kg.train_degree, known,
                protocols=("full",), batch_size=args.eval_batch_size,
            )
            vmrr = float(next(r["MRR"] for r in val_rows if r["slice"] == "c4_overall"))
            print(f"[KLaR {args.data} s{args.seed}] ep {ep:02d}/{cfg['epochs']} loss={np.mean(losses):.4f} valid={vmrr:.4f}", flush=True)
            if vmrr > best_val:
                best_val, best_ep, bad = vmrr, ep, 0
                torch.save(model.state_dict(), best_ckpt)
            else:
                bad += 1
                if bad >= cfg["patience"]:
                    break

    train_time = round(time.time() - t0, 1)
    model.load_state_dict(torch.load(best_ckpt, map_location=device, weights_only=False))
    model.eval()

    # 1) Standard full + sampled-100 slice report (P4.2)
    test_rows = evaluate_klar_slices(
        model, kg.test_data, kg.total_data, kg.train_degree, known,
        protocols=("sampled", "full"), neg_sample_size_eval=100,
        seed=args.seed, batch_size=args.eval_batch_size,
    )

    # 2) Standardized softmax ROC-AUC / PR-AUC (1:1 & 1:100) / AURC (P3.3) + full ranks dump (P4.3)
    test_np = np.asarray(kg.test_data, dtype=np.int64)
    f_test = FilterIndex(test_np, kg.total_data)
    R = kg.num_rels
    with torch.no_grad():
        z_all, _, _ = model.compute_entity_representations()

        def _klar_score(qe: torch.Tensor, qr: torch.Tensor) -> torch.Tensor:
            if (qr >= R).all():
                return model.decoder.score_all_heads(z_all, qr - R, qe)
            return model.decoder.score_all_tails(z_all, qe, qr)

        # Compute full ranks via native decoder for exact parity
        E = len(test_np)
        ranks = np.empty(2 * E, dtype=np.float64)
        tt = torch.as_tensor(test_np, dtype=torch.long, device=device)
        for side in (0, 1):
            for s in range(0, E, args.eval_batch_size):
                b = tt[s : s + args.eval_batch_size]
                B = len(b)
                q0 = side * E + s
                if side == 1:
                    sc = model.decoder.score_all_tails(z_all, b[:, 0], b[:, 1]).float()
                    ans = b[:, 2]
                else:
                    sc = model.decoder.score_all_heads(z_all, b[:, 1], b[:, 2]).float()
                    ans = b[:, 0]
                tgt = sc.gather(1, ans.view(-1, 1))
                rf, cf = f_test.rows_cols(q0, q0 + B)
                if len(rf):
                    sc[rf.to(device), cf.to(device)] = float("-inf")
                gt_cnt = (sc > tgt).sum(1).double()
                eq_cnt = (sc == tgt).sum(1).double() - 1.0
                ranks[q0 : q0 + B] = (1.0 + gt_cnt + 0.5 * eq_cnt.clamp_min(0.0)).cpu().numpy()

    ranks_dir = KLAR_DIR / "output" / "ranks"
    ranks_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(ranks_dir / f"{args.data}__KLaR_{args.encoder}__s{args.seed}{args.tag}.npz", ranks=ranks)

    softmax_auc = eval_softmax_metrics(_klar_score, kg, test_np, f_test, device, batch_size=args.eval_batch_size)
    rec = {
        "data": args.data,
        "model": "KLaR",
        "encoder": args.encoder,
        "seed": args.seed,
        "tag": args.tag,
        "best_epoch": best_ep,
        "best_valid_mrr": best_val,
        "train_time_s": train_time,
        "test_rows": test_rows,
        "softmax_auc": softmax_auc,
    }
    with open(out_dir / f"results_{args.data}_a100.jsonl", "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(
        f"[KLaR DONE] {args.data} s{args.seed} | full MRR={softmax_auc['MRR']:.4f} "
        f"ROC={softmax_auc['roc_auc']:.4f} PR1:1={softmax_auc['pr_auc_1v1']:.4f} PR1:100={softmax_auc['pr_auc_1v100']:.4f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
