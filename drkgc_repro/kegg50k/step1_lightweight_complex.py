"""DrKGC step 1 (Candidate Retriever, paper sec. 3.4) on Kegg50k.

M_S = ComplEx, the best structure-based model of E1 on Kegg50k (user decision 2026-12-13):
d=400, lr=3e-3, N3=0.01, seed 42, 1-vs-All CE with reciprocal relations (baselines_kge recipe),
best epoch by full filtered valid MRR.

Outputs (out_dir):
  entity_embeddings.pt   float32 [N, 400]  global structural embeddings E_global (row = entity id)
  candidates_{valid,test}.json  one record per query (tail + head prediction of every triple):
      triple_id, type, query_entity_id, rank_entities_id (top-20, filtered), rank (filtered rank of gold)
Candidates follow the paper: scores over {e | (e, r_q, t_q) not in T} (T = train+valid+test),
the gold answer is kept; top-k (k=20) by score.

usage (FuseLinker venv): python drkgc_repro/kegg50k/step1_lightweight_complex.py --out drkgc_repro/data/kegg50k
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from fuselinker_plus.data import load_kg  # noqa: E402
from baselines_kge.kge_models import MODELS  # noqa: E402
from baselines_kge.run_kge import FilterIndex, full_ranks  # noqa: E402

K = 20


@torch.no_grad()
def topk_candidates(model, triples, total, R, device, k=K, batch=512):
    """For every triple: tail query (h, r, ?) then head query (?, r, t) via reciprocal relation."""
    tails, heads = defaultdict(set), defaultdict(set)
    for h, r, t in total.tolist():
        tails[(h, r)].add(t)
        heads[(r, t)].add(h)
    model.eval()
    ctx = model.prepare()
    T = torch.as_tensor(triples, dtype=torch.long, device=device)
    recs = []
    for s in range(0, len(T), batch):
        b = T[s:s + batch]
        for typ in ("predicted_tail", "predicted_head"):
            if typ == "predicted_tail":
                q_e, q_r, ans = b[:, 0], b[:, 1], b[:, 2]
            else:
                q_e, q_r, ans = b[:, 2], b[:, 1] + R, b[:, 0]
            scores = model.score_all(q_e, q_r, ctx).float()
            for i in range(len(b)):
                h, r, t = b[i].tolist()
                known = tails[(h, r)] if typ == "predicted_tail" else heads[(r, t)]
                gold = int(ans[i])
                mask = [e for e in known if e != gold]
                if mask:
                    scores[i, mask] = float("-inf")
            order = torch.argsort(scores, dim=1, descending=True, stable=True)
            gold_pos = (order == ans.view(-1, 1)).nonzero()[:, 1] + 1
            top = order[:, :k].cpu().numpy()
            for i in range(len(b)):
                h, r, t = b[i].tolist()
                recs.append({
                    "triple_id": [h, r, t],
                    "type": typ,
                    "query_entity_id": h if typ == "predicted_tail" else t,
                    "rank_entities_id": [int(x) for x in top[i]],
                    "rank": int(gold_pos[i]),
                })
    # keep the per-triple order: tail query then head query of the same triple
    n = len(triples)
    out = []
    for s in range(0, n, batch):
        m = min(batch, n - s)
        base = 2 * s
        tail_part = recs[base:base + m]
        head_part = recs[base + m:base + 2 * m]
        for a, c in zip(tail_part, head_part):
            out += [a, c]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--dim", type=int, default=400)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--reg", type=float, default=0.01)
    ap.add_argument("--ls", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max_epochs", type=int, default=300)
    ap.add_argument("--eval_every", type=int, default=5)
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--batch", type=int, default=1024)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda")
    kg = load_kg("kegg50k")
    N, R = kg.num_nodes, kg.num_rels
    train = kg.train_data
    recip = np.concatenate([train, np.stack([train[:, 2], train[:, 1] + R, train[:, 0]], 1)], 0)
    recip_t = torch.as_tensor(recip, dtype=torch.long, device=device)
    f_valid = FilterIndex(kg.valid_data, kg.total_data)
    f_test = FilterIndex(kg.test_data, kg.total_data)

    model = MODELS["ComplEx"](N, 2 * R, args.dim).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    best, bad, hist = (-1.0, None, 0), 0, []
    for ep in range(1, args.max_epochs + 1):
        model.train()
        perm = torch.randperm(len(recip_t), device=device)
        for s in range(0, len(perm), args.batch):
            b = recip_t[perm[s:s + args.batch]]
            logits = model.score_all(b[:, 0], b[:, 1], model.prepare())
            loss = F.cross_entropy(logits, b[:, 2], label_smoothing=args.ls)
            if args.reg > 0:
                loss = loss + args.reg * model.reg(b[:, 0], b[:, 1], b[:, 2])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        if ep % args.eval_every == 0:
            mrr = float((1.0 / full_ranks(model, kg.valid_data, f_valid, R, device)).mean())
            hist.append((ep, mrr))
            print(f"ep {ep} valid MRR {mrr:.4f}", flush=True)
            if mrr > best[0]:
                best, bad = (mrr, copy.deepcopy(model.state_dict()), ep), 0
            else:
                bad += 1
                if bad >= args.patience:
                    break
    model.load_state_dict(best[1])
    vr = full_ranks(model, kg.valid_data, f_valid, R, device)
    tr = full_ranks(model, kg.test_data, f_test, R, device)
    summ = {
        "model": "ComplEx", "dim": args.dim, "lr": args.lr, "reg": args.reg, "seed": args.seed,
        "best_epoch": best[2], "history": hist,
        "valid_MRR": float((1 / vr).mean()), "test_MRR": float((1 / tr).mean()),
        "test_H@1": float((tr <= 1).mean()), "test_H@10": float((tr <= 10).mean()),
        "test_H@20": float((tr <= 20).mean()), "valid_H@20": float((vr <= 20).mean()),
        "num_nodes": N, "num_rels": R,
    }
    print(json.dumps(summ, indent=1))

    torch.save(model.E.detach().float().cpu().clone(), out / "entity_embeddings.pt")
    torch.save(best[1], out / "complex_state_dict.pt")
    for name, trip in (("valid", kg.valid_data), ("test", kg.test_data)):
        recs = topk_candidates(model, trip, kg.total_data, R, device)
        with open(out / f"candidates_{name}.json", "w") as f:
            json.dump(recs, f)
        rk = np.array([r["rank"] for r in recs])
        summ[f"{name}_cand_MRR_strict"] = float((1 / rk).mean())
        summ[f"{name}_gold_in_top{K}"] = float((rk <= K).mean())
        print(name, len(recs), "queries; strict-rank MRR %.4f; gold in top-20 %.4f" % ((1 / rk).mean(), (rk <= K).mean()))
    with open(out / "lightweight_summary.json", "w") as f:
        json.dump(summ, f, indent=1)


if __name__ == "__main__":
    main()
