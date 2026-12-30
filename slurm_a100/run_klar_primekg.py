#!/usr/bin/env python3
"""Parameterized A100 runner for P0.4: KLaR on PrimeKG.

Supports matched budgets (`b1200` = 1,200 steps; `ep4` = full 4 epochs),
3 seeds (42/43/44) x 3 encoders (pubmedbert/bert/flant5), and full test evaluation
(`--test_subset 0`, all 405,018 PrimeKG test edges) under both `sampled` and `full`
protocols (identical c1..c4 slices as PrismLink / FL-MoE / PrismLink-Lite).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
KLAR_DIR = ROOT / "klar"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(KLAR_DIR))

from fuselinker_plus import data as fdata  # noqa: E402
from fuselinker_plus import evaluate as feval  # noqa: E402
from klar.model.klar_net import KLaRLightningModule  # noqa: E402
from klar.scripts.run_primekg import evaluate_klar_slices  # noqa: E402
from train_klar import seed_everything  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description="P0.4 KLaR on PrimeKG (A100 full test)")
    ap.add_argument("--encoder", required=True, choices=["pubmedbert", "bert", "flant5"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--budget", required=True, choices=["b600", "b1200", "ep4"])
    ap.add_argument("--batch_size", type=int, default=2048)
    ap.add_argument("--eval_batch_size", type=int, default=1024)
    ap.add_argument("--valid_subset", type=int, default=0, help="0 = full valid")
    ap.add_argument("--test_subset", type=int, default=0, help="0 = full test")
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--d_s", type=int, default=256)
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--num_rgnn_layers", type=int, default=2)
    ap.add_argument("--num_experts", type=int, default=64)
    ap.add_argument("--top_k", type=int, default=4)
    ap.add_argument("--num_negatives", type=int, default=128)
    ap.add_argument("--tag", default="_a100_full")
    args = ap.parse_args()

    if torch.cuda.is_available():
        torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    pro_dir = KLAR_DIR / "data" / "primekg" / "pro_data"
    out_dir = KLAR_DIR / "output" / "primekg"
    out_dir.mkdir(parents=True, exist_ok=True)

    text_emb_path = pro_dir / f"text_emb_{args.encoder}.pt"
    train_pt_path = pro_dir / "train_triples.pt"
    if not text_emb_path.is_file():
        raise FileNotFoundError(f"Missing KLaR text embedding: {text_emb_path}")

    kg = fdata.load_kg("primekg")
    known = feval._known_index(kg.total_data)

    if train_pt_path.is_file():
        train_pt = torch.load(train_pt_path, map_location="cpu", weights_only=False)
    else:
        train_pt = torch.from_numpy(kg.train_data).long()

    val_eval_np = kg.valid_data
    if args.valid_subset and len(val_eval_np) > args.valid_subset:
        idx = np.random.RandomState(42).choice(len(val_eval_np), args.valid_subset, replace=False)
        val_eval_np = val_eval_np[idx]

    test_eval_np = kg.test_data
    if args.test_subset and len(test_eval_np) > args.test_subset:
        idx = np.random.RandomState(42).choice(len(test_eval_np), args.test_subset, replace=False)
        test_eval_np = test_eval_np[idx]

    seed_everything(args.seed)
    text_emb = torch.load(text_emb_path, map_location="cpu", weights_only=False)

    exp_name = f"KLaR_{args.encoder}_s{args.seed}_{args.budget}{args.tag}"
    ckpt_dir = out_dir / exp_name
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt = ckpt_dir / "best_model.pt"

    print(
        f"=== KLaR PrimeKG | enc={args.encoder} | seed={args.seed} | budget={args.budget} "
        f"| valid={len(val_eval_np)} | test={len(test_eval_np)} | device={device} ===",
        flush=True,
    )

    t0 = time.time()
    model = KLaRLightningModule(
        num_entities=kg.num_nodes,
        num_relations=kg.num_rels,
        text_embeddings=text_emb,
        train_triples=train_pt,
        all_true_triples=torch.from_numpy(kg.total_data).long(),
        d_s=args.d_s,
        d=args.d,
        num_rgnn_layers=args.num_rgnn_layers,
        num_experts=args.num_experts,
        top_k=args.top_k,
        num_negatives=args.num_negatives,
        lr=args.lr,
        weight_decay=args.weight_decay,
        dropout=0.1,
    ).to(device)

    train_gpu = train_pt.to(device)
    num_train = len(train_gpu)
    steps_per_full_epoch = (num_train + args.batch_size - 1) // args.batch_size

    if args.budget == "b600":
        n_epochs = 3
        steps_per_epoch = 200   # 3 x 200 = 600 steps
        eval_every = 3
    elif args.budget == "b1200":
        n_epochs = 6
        steps_per_epoch = 200   # 6 x 200 = 1,200 steps
        eval_every = 3
    else:
        n_epochs = 4
        steps_per_epoch = steps_per_full_epoch  # full 4 epochs
        eval_every = 1

    total_steps = n_epochs * steps_per_epoch
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=1e-5)

    best_val_mrr = -1.0
    best_epoch = 0
    global_it = 0
    history = []

    for epoch in range(1, n_epochs + 1):
        model.train()
        perm = torch.randperm(num_train, device=device)
        ep_losses = []
        for step in range(steps_per_epoch):
            s0 = step * args.batch_size
            s1 = min(s0 + args.batch_size, num_train)
            if s0 >= num_train:
                break
            global_it += 1
            batch = train_gpu[perm[s0:s1]]
            optimizer.zero_grad(set_to_none=True)
            loss = model.training_step(batch, step)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            ep_losses.append(float(loss.item()))

        mean_loss = float(np.mean(ep_losses))
        print(f"[KLaR {args.encoder} {args.budget}] ep {epoch:02d}/{n_epochs} (step {global_it}) | loss={mean_loss:.4f}", flush=True)

        if epoch % eval_every == 0 or epoch == n_epochs:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            val_rows = evaluate_klar_slices(
                model,
                val_eval_np,
                kg.total_data,
                kg.train_degree,
                known,
                protocols=("full",),
                batch_size=args.eval_batch_size,
            )
            val_c4 = next(r for r in val_rows if r["slice"] == "c4_overall")
            val_c2 = next(r for r in val_rows if r["slice"] == "c2_one_seen")
            val_mrr = float(val_c4["MRR"])
            history.append({"epoch": epoch, "step": global_it, "loss": mean_loss, "valid_mrr": val_mrr})
            print(
                f"[KLaR valid] ep {epoch:02d} (step {global_it}) | valid c4 MRR={val_mrr:.4f} | "
                f"c2 MRR={val_c2['MRR']:.4f} | MR={val_c4['MR']:.1f}",
                flush=True,
            )
            if val_mrr > best_val_mrr:
                best_val_mrr = val_mrr
                best_epoch = epoch
                torch.save(model.state_dict(), best_ckpt)

    train_time = round(time.time() - t0, 1)
    model.load_state_dict(torch.load(best_ckpt, map_location=device, weights_only=False))
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    test_rows = evaluate_klar_slices(
        model,
        test_eval_np,
        kg.total_data,
        kg.train_degree,
        known,
        protocols=("sampled", "full"),
        neg_sample_size_eval=100,
        seed=args.seed,
        batch_size=args.eval_batch_size,
    )
    total_time = round(time.time() - t0, 1)
    for r in test_rows:
        print(
            f"[KLaR test] {r['protocol']:7s} {r['slice']:15s} n={r['n_edges']:6d} MRR={r['MRR']:.4f} "
            f"H@1={r['H@1']:.4f} H@3={r['H@3']:.4f} H@10={r['H@10']:.4f} MR={r['MR']:.1f}",
            flush=True,
        )

    rec = {
        "data": "primekg",
        "model": "KLaR",
        "encoder": args.encoder,
        "seed": args.seed,
        "budget": args.budget,
        "tag": args.tag,
        "steps": global_it,
        "best_epoch": best_epoch,
        "best_valid_mrr": best_val_mrr,
        "valid_edges": len(val_eval_np),
        "test_edges": len(test_eval_np),
        "train_time_s": train_time,
        "total_time_s": total_time,
        "history": history,
        "test_rows": test_rows,
    }
    per_run_json = out_dir / f"results_primekg_{args.encoder}_s{args.seed}_{args.budget}{args.tag}.json"
    per_run_json.write_text(json.dumps(rec, indent=2))
    with open(out_dir / "results_primekg_a100.jsonl", "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(f"[DONE] Saved {per_run_json} (best_val={best_val_mrr:.4f}, total={total_time:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
