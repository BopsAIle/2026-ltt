"""Measure reference traditional KGE baselines on `suppkg_v1` and `hetionet_aligned` (strictly into `fuselinker_v2/results/baselines_extra.jsonl`, never touching `baselines_kge/out/`)."""
from __future__ import annotations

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
from baselines_kge.run_kge import FilterIndex, default_schedule, full_ranks, slice_rows  # noqa: E402
from fuselinker_plus.data import load_kg  # noqa: E402

EXTRA_OUT = ROOT / "fuselinker_v2" / "results" / "baselines_extra.jsonl"


def run_one(data: str, model_name: str, dim: int, lr: float, reg: float = 0.0, seed: int = 42):
    sched = default_schedule(data)
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda:0")
    try:
        torch.cuda.set_per_process_memory_fraction(0.35, device=device)
    except Exception:
        pass

    kg = load_kg(data)
    N, R = kg.num_nodes, kg.num_rels
    tr = kg.train_data
    recip = np.concatenate([tr, np.stack([tr[:, 2], tr[:, 1] + R, tr[:, 0]], 1)], 0)
    recip_t = torch.as_tensor(recip, dtype=torch.long, device=device)

    rng = np.random.RandomState(0)
    valid = kg.valid_data
    if len(valid) > 5000:
        valid = valid[np.sort(rng.choice(len(valid), 5000, replace=False))]
    f_valid = FilterIndex(valid, kg.total_data)
    test = kg.test_data
    f_test = FilterIndex(test, kg.total_data)

    model = MODELS[model_name](N, 2 * R, dim).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    best = (-1.0, None, 0)
    bad = 0
    t0 = time.time()
    for ep in range(1, sched["max_epochs"] + 1):
        model.train()
        perm = torch.randperm(len(recip_t), device=device)
        for s in range(0, len(perm), sched["batch"]):
            b = recip_t[perm[s : s + sched["batch"]]]
            logits = model.score_all(b[:, 0], b[:, 1], None)
            loss = F.cross_entropy(logits, b[:, 2], label_smoothing=0.05)
            if reg > 0 and model.uses_n3:
                loss = loss + reg * model.reg(b[:, 0], b[:, 1], b[:, 2])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        if ep % sched["eval_every"] == 0 or ep == sched["max_epochs"]:
            vr = full_ranks(model, valid, f_valid, R, device)
            mrr = float((1.0 / vr).mean())
            if mrr > best[0]:
                best = (mrr, copy.deepcopy(model.state_dict()), ep)
                bad = 0
            else:
                bad += 1
                if bad >= sched["patience"]:
                    break
    dt = time.time() - t0
    model.load_state_dict(best[1])
    tr_ranks = full_ranks(model, test, f_test, R, device)
    rows = slice_rows(tr_ranks, test, kg.train_degree)
    c4 = next(r for r in rows if r["slice"] == "c4_overall")
    c2 = next(r for r in rows if r["slice"] == "c2_one_seen")
    print(
        f"[REF] {data:16s} {model_name:10s} d={dim} lr={lr}: val={best[0]:.4f} (ep {best[2]}) | "
        f"test c4 MRR={c4['MRR']:.4f} H@1={c4['H@1']:.4f} H@10={c4['H@10']:.4f} c2 MRR={c2['MRR']:.4f} ({dt:.1f}s)",
        flush=True,
    )
    EXTRA_OUT.parent.mkdir(parents=True, exist_ok=True)
    rec = {
        "data": data,
        "model": model_name,
        "dim": dim,
        "lr": lr,
        "reg": reg,
        "seed": seed,
        "tag": f"_d{dim}_lr{lr}_reg{reg}",
        "best_epoch": best[2],
        "best_valid_mrr": best[0],
        "train_time_s": round(dt, 1),
        "test": rows,
    }
    with open(EXTRA_OUT, "a") as f:
        f.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    targets = sys.argv[1].split(",") if len(sys.argv) > 1 else ["suppkg_v1", "hetionet_aligned"]
    for ds in targets:
        for mname, d, lr in [
            ("ComplEx", 400, 1e-3),
            ("ComplEx", 400, 3e-3),
            ("Analogy", 400, 1e-3),
            ("Analogy", 400, 3e-3),
            ("DistMult", 400, 1e-3),
            ("TransE", 400, 1e-3),
            ("RotatE", 400, 1e-3),
            ("ConvE", 200, 1e-3),
        ]:
            run_one(ds, mname, d, lr, reg=0.0, seed=42)
