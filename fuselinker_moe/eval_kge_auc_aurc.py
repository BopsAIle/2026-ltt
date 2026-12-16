"""Train & evaluate top KGE/GNN baselines on AUC, PR-AUC, and AURC (Risk-Coverage) under exact FL-MoE protocol."""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from baselines_kge.kge_models import MODELS  # noqa: E402
from baselines_kge.run_kge import FilterIndex, default_schedule, full_ranks  # noqa: E402
from fuselinker_plus import data as fdata  # noqa: E402
from fuselinker_plus.evaluate import _known_index  # noqa: E402
from fuselinker_moe.eval_auc_aurc import compute_aurc_metrics, fast_roc_pr_auc  # noqa: E402


@torch.no_grad()
def evaluate_kge_auc_aurc(model, kg, test_triples, f_test, device, batch_size: int = 256, neg_k: int = 100) -> dict:
    model.eval()
    ctx = model.prepare()
    N, R = kg.num_nodes, kg.num_rels
    E = len(test_triples)
    Q = 2 * E
    n_cand = (N - np.diff(f_test.offs)).astype(np.float64)

    tails_map, heads_map = _known_index(kg.total_data)
    rng = np.random.default_rng(0)
    uniq_nodes = np.unique(test_triples[:, [0, 2]])

    ranks = np.empty(Q, dtype=np.float64)
    conf = {c: np.empty(Q, dtype=np.float64) for c in ("margin", "msp", "neg_entropy", "max_logit")}
    pos_sc = np.empty(Q, dtype=np.float64)
    neg_sc = np.empty((Q, neg_k), dtype=np.float32)

    tt = torch.as_tensor(np.asarray(test_triples, dtype=np.int64), dtype=torch.long, device=device)
    for side in (0, 1):
        for s in range(0, E, batch_size):
            b = tt[s : s + batch_size]
            B = len(b)
            q_e, q_r, ans = (b[:, 2], b[:, 1] + R, b[:, 0]) if side == 0 else (b[:, 0], b[:, 1], b[:, 2])
            q0 = side * E + s
            sc = model.score_all(q_e, q_r, ctx).float()
            tgt = sc.gather(1, ans.view(-1, 1)).clone()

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
            pos_sc[q0 : q0 + B] = tgt.squeeze(1).cpu().numpy()
            neg_sc[q0 : q0 + B] = sc.gather(1, cands_t).cpu().numpy()

            rows_f, cols_f = f_test.rows_cols(q0, q0 + B)
            if len(rows_f):
                sc[rows_f.to(device), cols_f.to(device)] = float("-inf")
            gt = (sc > tgt).sum(1).double()
            eq = (sc == tgt).sum(1).double() - 1.0
            ranks[q0 : q0 + B] = (1.0 + gt + 0.5 * eq).cpu().numpy()

            top2, _ = torch.topk(sc, k=2, dim=1)
            conf["margin"][q0 : q0 + B] = (top2[:, 0] - top2[:, 1]).cpu().numpy()
            conf["max_logit"][q0 : q0 + B] = top2[:, 0].cpu().numpy()
            lse = torch.logsumexp(sc, dim=1)
            conf["msp"][q0 : q0 + B] = torch.exp(top2[:, 0] - lse).cpu().numpy()
            probs = torch.softmax(sc, dim=1)
            log_probs = torch.where(probs > 0, torch.log(probs.clamp(min=1e-12)), torch.zeros_like(probs))
            conf["neg_entropy"][q0 : q0 + B] = (probs * log_probs).sum(1).cpu().numpy()

    roc_pr = fast_roc_pr_auc(pos_sc, neg_sc)
    aurc_d = {c: compute_aurc_metrics(conf[c], ranks) for c in conf}
    return {
        "MRR": float((1.0 / ranks).mean()),
        "H@1": float((ranks <= 1).mean()),
        "H@3": float((ranks <= 3).mean()),
        "H@10": float((ranks <= 10).mean()),
        "MR": float(ranks.mean()),
        "AUC_rank": float((1.0 - (ranks - 1.0) / np.maximum(n_cand - 1.0, 1.0)).mean()),
        **roc_pr,
        "aurc": aurc_d,
    }


def train_and_eval_one(ds: str, model_name: str, dim: int, lr: float, reg: float, seed: int, device: torch.device) -> dict:
    t0 = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)
    kg = fdata.load_kg(ds)
    N, R = kg.num_nodes, kg.num_rels
    sched = default_schedule(ds)

    train = kg.train_data
    recip = np.concatenate([train, np.stack([train[:, 2], train[:, 1] + R, train[:, 0]], 1)], 0)
    recip_t = torch.as_tensor(recip, dtype=torch.long, device=device)

    rng = np.random.RandomState(0)
    valid = kg.valid_data
    if len(valid) > 5000:
        valid = valid[np.sort(rng.choice(len(valid), 5000, replace=False))]
    f_valid = FilterIndex(valid, kg.total_data)
    test = kg.test_data
    f_test = FilterIndex(test, kg.total_data)

    extra = {"train_triples": torch.as_tensor(train, dtype=torch.long)} if model_name == "RGCN" else {}
    model = MODELS[model_name](N, 2 * R, dim, **extra).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    best = (-1.0, None, 0)
    bad = 0
    for ep in range(1, sched["max_epochs"] + 1):
        model.train()
        perm = torch.randperm(len(recip_t), device=device)
        for s in range(0, len(perm), sched["batch"]):
            b = recip_t[perm[s : s + sched["batch"]]]
            ctx = model.prepare()
            sc = model.score_all(b[:, 0], b[:, 1], ctx)
            loss = F.cross_entropy(sc, b[:, 2], label_smoothing=0.05)
            if reg > 0 and model.uses_n3:
                loss = loss + reg * model.reg(b[:, 0], b[:, 1], b[:, 2])
            opt.zero_grad()
            loss.backward()
            opt.step()

        if ep % sched["eval_every"] == 0 or ep == sched["max_epochs"]:
            vr = full_ranks(model, valid, f_valid, R, device, batch=256)
            mrr = float((1.0 / vr).mean())
            if mrr > best[0]:
                best = (mrr, copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()}), ep)
                bad = 0
            else:
                bad += 1
                if bad >= sched["patience"]:
                    break

    model.load_state_dict(best[1])
    res = evaluate_kge_auc_aurc(model, kg, test, f_test, device, batch_size=256)
    res.update({"data": ds, "model": model_name, "dim": dim, "lr": lr, "reg": reg, "seed": seed, "best_ep": best[2], "time_s": round(time.time() - t0, 1)})
    print(
        f"[KGE] {ds} | {model_name} (d={dim}, lr={lr}, reg={reg}, s={seed}) ep{best[2]} {res['time_s']}s | "
        f"MRR={res['MRR']:.4f} AUC_rank={res['AUC_rank']:.5f} ROC-AUC={res['roc_auc']:.4f} PR-AUC(1:1)={res['pr_auc_1v1']:.4f} | "
        f"AURC@10(margin)={res['aurc']['margin']['AURC_@10']:.4f} AURC@10(msp)={res['aurc']['msp']['AURC_@10']:.4f}",
        flush=True,
    )
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--out", default=str(ROOT / "fuselinker_moe" / "results" / "kge_auc_aurc.json"))
    args = p.parse_args()
    dev = torch.device(f"cuda:{args.gpu}")

    jobs = [
        # KEGG50k best fast KGE models (ComplEx, RotatE, TransE)
        ("kegg50k", "ComplEx", 400, 3e-3, 0.01, 42),
        ("kegg50k", "RotatE", 400, 1e-3, 0.0, 42),
        ("kegg50k", "TransE", 400, 3e-3, 0.0, 42),
        # Hetionet best fast KGE/GNN models (RotatE, ComplEx, RGCN)
        ("hetionet_aligned", "RotatE", 400, 3e-3, 0.0, 42),
        ("hetionet_aligned", "ComplEx", 400, 1e-3, 0.01, 42),
        ("hetionet_aligned", "RGCN", 200, 1e-3, 0.0, 42),
        # SuppKG best fast KGE/GNN models (RGCN, ComplEx)
        ("suppkg_v1", "RGCN", 200, 1e-3, 0.0, 42),
        ("suppkg_v1", "ComplEx", 400, 1e-3, 0.01, 42),
    ]
    out = [train_and_eval_one(*j, device=dev) for j in jobs]
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(f"[Saved] {out_p}", flush=True)


if __name__ == "__main__":
    main()
