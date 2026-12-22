"""E1 - classic KGE / GNN baselines under the clean FuseLinker++ protocol.

Same splits and entity index as FuseLinker++ (fuselinker_plus.data.load_kg), same ranking:
full filtered ranking over all N nodes, every other known train/valid/test triple removed,
ties counted as half, query order = all head queries then all tail queries.

Training: 1-vs-All cross-entropy with reciprocal relations, label smoothing 0.05 (as FL++),
Adam, model selection by full filtered MRR on valid (a fixed 5,000-edge subset on the large
graphs), early stopping.

usage: python -m baselines_kge.run_kge --data kegg50k --model ComplEx --lr 1e-3 --reg 0 --seed 42
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fuselinker_plus.data import load_kg  # noqa: E402
from fuselinker_plus.evaluate import SLICES, metrics_for, slice_masks  # noqa: E402

from baselines_kge.kge_models import MODELS  # noqa: E402

OUT_DIR = ROOT / "baselines_kge" / "out"


# ---------------------------------------------------------------- filtered ranking
class FilterIndex:
    """Precomputed filter lists for one split: for query q (side*E + i) the known entities
    other than the answer, stored CSR-style."""

    def __init__(self, triples, total_data):
        tails, heads = defaultdict(list), defaultdict(list)
        for h, r, t in np.asarray(total_data).tolist():
            tails[(h, r)].append(t)
            heads[(r, t)].append(h)
        tails = {k: np.unique(v) for k, v in tails.items()}
        heads = {k: np.unique(v) for k, v in heads.items()}
        E = len(triples)
        cols, offs = [], [0]
        for side in (0, 1):
            for h, r, t in np.asarray(triples).tolist():
                known = heads[(r, t)] if side == 0 else tails[(h, r)]
                ans = h if side == 0 else t
                k = known[known != ans]
                cols.append(k)
                offs.append(offs[-1] + len(k))
        self.cols = torch.from_numpy(np.concatenate(cols).astype(np.int64)) if cols else torch.empty(0, dtype=torch.long)
        self.offs = np.asarray(offs, dtype=np.int64)
        self.E = E

    def rows_cols(self, q0, q1):
        a, b = self.offs[q0], self.offs[q1]
        cols = self.cols[a:b]
        counts = np.diff(self.offs[q0 : q1 + 1])
        rows = torch.from_numpy(np.repeat(np.arange(q1 - q0), counts))
        return rows, cols


@torch.no_grad()
def full_ranks(model, triples, fidx, num_rels, device, batch=512):
    model.eval()
    ctx = model.prepare()
    triples_t = torch.as_tensor(np.asarray(triples), dtype=torch.long, device=device)
    E = len(triples_t)
    out = np.empty(2 * E, dtype=np.float64)
    for side in (0, 1):
        for s in range(0, E, batch):
            b = triples_t[s : s + batch]
            if side == 0:          # (?, r, t)  ->  (t, r + R, ?)
                q_e, q_r, ans = b[:, 2], b[:, 1] + num_rels, b[:, 0]
            else:
                q_e, q_r, ans = b[:, 0], b[:, 1], b[:, 2]
            scores = model.score_all(q_e, q_r, ctx).float()
            target = scores.gather(1, ans.view(-1, 1)).clone()
            q0 = side * E + s
            rows, cols = fidx.rows_cols(q0, q0 + len(b))
            if len(rows):
                scores[rows.to(device), cols.to(device)] = float("-inf")
            greater = (scores > target).sum(1).double()
            equal = (scores == target).sum(1).double() - 1.0
            out[q0 : q0 + len(b)] = (1.0 + greater + 0.5 * equal).cpu().numpy()
    return out


def slice_rows(ranks, triples, train_degree):
    train_degree = np.asarray(train_degree)
    masks = slice_masks(np.asarray(triples), train_degree > 0)
    answer_deg = np.concatenate([train_degree[triples[:, 0]], train_degree[triples[:, 2]]])
    rows = []
    for name in SLICES:
        m = masks[name]
        qm = np.concatenate([m, m])
        row = {"slice": name, "n_edges": int(m.sum()), "n_queries": int(qm.sum())}
        row.update(metrics_for(ranks, qm, answer_deg))
        rows.append(row)
    return rows


# ---------------------------------------------------------------- training
def default_schedule(name):
    if name == "kegg50k":
        return dict(max_epochs=300, eval_every=5, patience=4, batch=1024, test_subset=0)
    if name == "primekg":
        # same 50,000-edge test subset as FuseLinker++ (train.py: RandomState(42).choice, unsorted)
        return dict(max_epochs=4, eval_every=1, patience=2, batch=2048, test_subset=50000)
    return dict(max_epochs=60, eval_every=2, patience=3, batch=2048, test_subset=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", required=True, choices=sorted(MODELS))
    ap.add_argument("--dim", type=int, default=200)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--reg", type=float, default=0.0)
    ap.add_argument("--ls", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max_epochs", type=int)
    ap.add_argument("--eval_every", type=int)
    ap.add_argument("--patience", type=int)
    ap.add_argument("--batch", type=int)
    ap.add_argument("--valid_subset", type=int, default=5000)
    ap.add_argument("--test_subset", type=int)
    ap.add_argument("--max_steps", type=int, default=0, help="stop after this many optimiser steps (budget runs)")
    ap.add_argument("--tag", default="")
    ap.add_argument("--save_ranks", action="store_true")
    ap.add_argument("--save_ckpt", default="", help="path to torch.save the best state_dict (for case studies)")
    args = ap.parse_args()

    sched = default_schedule(args.data)
    for k in sched:
        if getattr(args, k) is None:
            setattr(args, k, sched[k])

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda")
    kg = load_kg(args.data)
    N, R = kg.num_nodes, kg.num_rels

    train = kg.train_data
    recip = np.concatenate([train, np.stack([train[:, 2], train[:, 1] + R, train[:, 0]], 1)], 0)
    recip_t = torch.as_tensor(recip, dtype=torch.long, device=device)

    rng = np.random.RandomState(0)                      # fixed valid subset, same for every run
    valid = kg.valid_data
    if args.valid_subset and len(valid) > args.valid_subset:
        valid = valid[np.sort(rng.choice(len(valid), args.valid_subset, replace=False))]
    t0 = time.time()
    f_valid = FilterIndex(valid, kg.total_data)
    test = kg.test_data
    if args.test_subset and len(test) > args.test_subset:
        test = test[np.random.RandomState(42).choice(len(test), args.test_subset, replace=False)]
    f_test = FilterIndex(test, kg.total_data)
    t_filter = time.time() - t0

    extra = {}
    if args.model == "RGCN":
        extra["train_triples"] = torch.as_tensor(train, dtype=torch.long)
    model = MODELS[args.model](N, 2 * R, args.dim, **extra).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    best = (-1.0, None, 0)
    history = []
    bad = 0
    step = 0
    stop = False
    t_train = time.time()
    for ep in range(1, args.max_epochs + 1):
        model.train()
        perm = torch.randperm(len(recip_t), device=device)
        tot = 0.0
        for s in range(0, len(perm), args.batch):
            b = recip_t[perm[s : s + args.batch]]
            ctx = model.prepare()
            logits = model.score_all(b[:, 0], b[:, 1], ctx)
            loss = F.cross_entropy(logits, b[:, 2], label_smoothing=args.ls)
            if args.reg > 0 and model.uses_n3:
                loss = loss + args.reg * model.reg(b[:, 0], b[:, 1], b[:, 2])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += loss.item() * len(b)
            step += 1
            if args.max_steps and step >= args.max_steps:
                stop = True
                break
        if stop or ep % args.eval_every == 0 or ep == args.max_epochs:
            vr = full_ranks(model, valid, f_valid, R, device)
            mrr = float((1.0 / vr).mean())
            history.append({"epoch": ep, "loss": tot / len(perm), "valid_mrr": mrr})
            print(f"[{args.data} {args.model} lr={args.lr} reg={args.reg} s={args.seed}] ep {ep} loss {tot/len(perm):.4f} valid MRR {mrr:.4f}", flush=True)
            if mrr > best[0]:
                best = (mrr, copy.deepcopy(model.state_dict()), ep)
                bad = 0
            else:
                bad += 1
                if bad >= args.patience:
                    break
        if stop:
            break
    train_time = time.time() - t_train

    model.load_state_dict(best[1])
    tr = full_ranks(model, test, f_test, R, device)
    rows = slice_rows(tr, test, kg.train_degree)
    rec = {
        "data": args.data, "model": args.model, "dim": args.dim, "lr": args.lr, "reg": args.reg,
        "ls": args.ls, "seed": args.seed, "batch": args.batch, "tag": args.tag,
        "best_epoch": best[2], "best_valid_mrr": best[0], "epochs_run": ep,
        "train_time_s": round(train_time, 1), "filter_build_s": round(t_filter, 1),
        "valid_subset": len(valid), "test_edges": len(test), "max_steps": args.max_steps, "steps": step,
        "history": history, "test": rows,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_DIR / f"results_{args.data}.jsonl", "a") as f:
        f.write(json.dumps(rec) + "\n")
    if args.save_ckpt:
        os.makedirs(os.path.dirname(args.save_ckpt), exist_ok=True)
        torch.save({"state_dict": best[1], "args": vars(args), "best_valid_mrr": best[0]}, args.save_ckpt)
        print(f"  saved checkpoint -> {args.save_ckpt}", flush=True)
    if args.save_ranks:
        rd = OUT_DIR / "ranks"
        rd.mkdir(exist_ok=True)
        np.savez_compressed(rd / f"{args.data}__{args.model}__s{args.seed}{args.tag}.npz", ranks=tr)
    c4 = [r for r in rows if r["slice"] == "c4_overall"][0]
    print(f"TEST {args.data} {args.model} seed {args.seed}: MRR {c4['MRR']:.4f} H@1 {c4['H@1']:.4f} H@10 {c4['H@10']:.4f} (best ep {best[2]}, {train_time:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
