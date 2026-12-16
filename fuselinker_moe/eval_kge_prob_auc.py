"""Quickly evaluate probability-calibrated ROC-AUC / PR-AUC (1:1 & 1:100) for fast KGE baselines + SuppKG FL-MoE."""
from __future__ import annotations

import copy
import json
import sys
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
from fuselinker_moe.eval_auc_aurc import fast_roc_pr_auc  # noqa: E402


@torch.no_grad()
def eval_kge_prob_roc(model, kg, test_triples, f_test, device, batch_size: int = 256, neg_k: int = 100) -> dict:
    model.eval()
    ctx = model.prepare()
    R = kg.num_rels
    E = len(test_triples)
    Q = 2 * E
    tails_map, heads_map = _known_index(kg.total_data)
    rng = np.random.default_rng(0)
    uniq_nodes = np.unique(test_triples[:, [0, 2]])
    pos_prob = np.empty(Q, dtype=np.float64)
    neg_prob = np.empty((Q, neg_k), dtype=np.float32)

    tt = torch.as_tensor(np.asarray(test_triples, dtype=np.int64), dtype=torch.long, device=device)
    for side in (0, 1):
        for s in range(0, E, batch_size):
            b = tt[s : s + batch_size]
            B = len(b)
            q_e, q_r, ans = (b[:, 2], b[:, 1] + R, b[:, 0]) if side == 0 else (b[:, 0], b[:, 1], b[:, 2])
            q0 = side * E + s
            sc = model.score_all(q_e, q_r, ctx).float()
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
            if len(rows_f):
                sc[rows_f.to(device), cols_f.to(device)] = float("-inf")
            probs = torch.softmax(sc, dim=1)
            pos_prob[q0 : q0 + B] = probs.gather(1, ans.view(-1, 1)).squeeze(1).cpu().numpy()
            neg_prob[q0 : q0 + B] = probs.gather(1, cands_t).cpu().numpy()
    return fast_roc_pr_auc(pos_prob, neg_prob)


def run_one(ds, model_name, dim, lr, reg, seed, device):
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
    best = (-1.0, None)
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
                best = (mrr, copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()}))
                bad = 0
            else:
                bad += 1
                if bad >= sched["patience"]:
                    break
    model.load_state_dict(best[1])
    rp = eval_kge_prob_roc(model, kg, test, f_test, device)
    print(f"[KGE Prob-AUC] {ds} {model_name}: prob_ROC={rp['roc_auc']:.4f} PR1:1={rp['pr_auc_1v1']:.4f} PR1:100={rp['pr_auc_1v100']:.4f}", flush=True)
    return {"data": ds, "model": model_name, **rp}


def main():
    dev = torch.device("cuda:0")
    jobs = [
        ("kegg50k", "ComplEx", 400, 3e-3, 0.01, 42),
        ("kegg50k", "RotatE", 400, 1e-3, 0.0, 42),
        ("hetionet_aligned", "RotatE", 400, 3e-3, 0.0, 42),
        ("hetionet_aligned", "ComplEx", 400, 1e-3, 0.01, 42),
        ("suppkg_v1", "ComplEx", 400, 1e-3, 0.01, 42),
    ]
    out = [run_one(*j, device=dev) for j in jobs]
    out_p = ROOT / "fuselinker_moe/results/kge_prob_auc.json"
    out_p.write_text(json.dumps(out, indent=2))
    print("[Saved]", out_p)


if __name__ == "__main__":
    main()
