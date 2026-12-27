"""Evaluate Pop and all 10 Table-2 KGE/GNN baselines on the shared N_cand=100 candidate sets.

Reuses existing local checkpoints where available (kegg50k RGCN/ComplEx/DistMult in
case-study/lite_cs/kge_ckpt/) and trains the remaining (dataset, model) pairs using the exact
winning configurations from baselines_kge/out/summary_e1.json (seed=42; PrimeKG Budget A =
1,200 steps matching Table 2 of main_elsevier.pdf).

Run with: FuseLinker2026/.venv/bin/python baselines_llm/eval_pop_and_kge.py
"""
from __future__ import annotations

import argparse
import copy
import json
import re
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
from baselines_llm.common import (  # noqa: E402
    DATASETS,
    RESULTS_DIR,
    compute_ranking_metrics,
    load_candidate_set,
)
from fuselinker_plus import data as fdata  # noqa: E402

KGE_ORDER = [
    "RGCN", "ComplEx", "DistMult", "Analogy", "TransE",
    "RotatE", "RESCAL", "ConvE", "TransR", "ProjE",
]

LOCAL_CKPTS = {
    ("kegg50k", "RGCN"): ROOT / "case-study/lite_cs/kge_ckpt/RGCN_s42.pt",
    ("kegg50k", "ComplEx"): ROOT / "case-study/lite_cs/kge_ckpt/ComplEx_s42.pt",
    ("kegg50k", "DistMult"): ROOT / "case-study/lite_cs/kge_ckpt/DistMult_s42.pt",
}


def parse_winning_configs() -> dict[tuple[str, str], dict]:
    """Load winning (dim, lr, reg, max_steps, batch) per (dataset, model) from summary_e1.json."""
    summary = json.loads((ROOT / "baselines_kge/out/summary_e1.json").read_text(encoding="utf-8"))
    out: dict[tuple[str, str], dict] = {}
    for row in summary:
        ds_raw = row["data"]
        if ds_raw == "primekg A(1200 bước)":
            ds = "primekg"
            max_steps = 1200
        elif ds_raw in DATASETS:
            ds = ds_raw
            max_steps = 0
        else:
            continue
        m = row["model"]
        cfg_str = row["config"]
        if cfg_str == "cs":
            dim, lr, reg = 400, 1e-3, 0.0
        else:
            dm = re.search(r"d(\d+)_lr([0-9.e-]+)_reg([0-9.e-]+)", cfg_str)
            assert dm, f"Cannot parse config {cfg_str} for {ds} {m}"
            dim, lr, reg = int(dm.group(1)), float(dm.group(2)), float(dm.group(3))
        sched = default_schedule(ds)
        batch = 8192 if (m == "RGCN" and ds in ("hetionet_aligned", "suppkg_v1") and max_steps == 0) else sched["batch"]
        out[(ds, m)] = {
            "dim": dim,
            "lr": lr,
            "reg": reg,
            "max_steps": max_steps,
            "batch": batch,
            "max_epochs": sched["max_epochs"],
            "eval_every": sched["eval_every"],
            "patience": sched["patience"],
            "ref_c4_mrr": float(row["c4_MRR"][0]),
        }
    return out


def eval_pop(ds_list: list[str]) -> dict:
    """Evaluate non-learned Pop baseline (per-relation tail frequency with global-degree tiebreak)."""
    out = {}
    for ds in ds_list:
        kg = fdata.load_kg(ds)
        N, R = int(kg.num_nodes), int(kg.num_rels)
        train = np.asarray(kg.train_data, dtype=np.int64)
        # Global train degree (matches Table 1 Pop: 0.0711 KEGG, 0.0368 Het, 0.0610 SuppKG, 0.2123 PrimeKG)
        global_deg = np.asarray(kg.train_degree, dtype=np.float64)
        # Also per-relation tail count (r, t)
        rel_tail = np.zeros((R, N), dtype=np.float64)
        np.add.at(rel_tail, (train[:, 1], train[:, 2]), 1.0)

        cset = load_candidate_set(ds)
        triples = cset["triples"]
        cands = cset["candidates"]
        gt_pos = cset["gt_pos"]

        # Exact Table-1 Pop uses global training degree; also compute relation-conditioned Pop for reference
        scores_global = global_deg[cands]
        scores_rel = rel_tail[triples[:, 1][:, None], cands] + 1e-9 * global_deg[cands]

        m_g = compute_ranking_metrics(scores_global, gt_pos)
        ranks_g = m_g.pop("ranks")
        m_g.update({"dataset": ds, "model": "Pop (global degree)"})

        m_r = compute_ranking_metrics(scores_rel, gt_pos)
        ranks_r = m_r.pop("ranks")
        m_r.update({"dataset": ds, "model": "Pop (per-rel tail freq)"})

        out[ds] = {"global": m_g, "per_rel": m_r}
        np.save(RESULTS_DIR / f"pop_global_{ds}_ranks.npy", ranks_g)
        np.save(RESULTS_DIR / f"pop_rel_{ds}_ranks.npy", ranks_r)
        print(
            f"[Pop global ] {ds:18s} | MRR={m_g['MRR']:.4f} H@1={m_g['Hits@1']:.4f} "
            f"H@3={m_g['Hits@3']:.4f} H@10={m_g['Hits@10']:.4f} MR={m_g['MR']:.2f}",
            flush=True,
        )
        print(
            f"[Pop per-rel] {ds:18s} | MRR={m_r['MRR']:.4f} H@1={m_r['Hits@1']:.4f} "
            f"H@3={m_r['Hits@3']:.4f} H@10={m_r['Hits@10']:.4f} MR={m_r['MR']:.2f}",
            flush=True,
        )
    (RESULTS_DIR / "results_pop.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


@torch.no_grad()
def score_kge_on_candidates(model, cset: dict, device: torch.device, batch_size: int = 256) -> tuple[dict, np.ndarray]:
    model.eval()
    ctx = model.prepare()
    triples = cset["triples"]
    cands = cset["candidates"]
    gt_pos = cset["gt_pos"]
    Q, K = cands.shape
    scores = np.empty((Q, K), dtype=np.float32)

    for s in range(0, Q, batch_size):
        e = min(s + batch_size, Q)
        h_t = torch.as_tensor(triples[s:e, 0], dtype=torch.long, device=device)
        r_t = torch.as_tensor(triples[s:e, 1], dtype=torch.long, device=device)
        c_t = torch.as_tensor(cands[s:e], dtype=torch.long, device=device)
        sc_all = model.score_all(h_t, r_t, ctx).float()
        scores[s:e] = sc_all.gather(1, c_t).cpu().numpy()

    m = compute_ranking_metrics(scores, gt_pos)
    ranks = m.pop("ranks")
    return m, ranks


def train_or_load_and_eval(
    ds: str,
    model_name: str,
    cfg: dict,
    kg,
    cset: dict,
    valid,
    f_valid,
    device: torch.device,
    seed: int = 42,
) -> tuple[dict, np.ndarray]:
    t0 = time.time()
    N, R = int(kg.num_nodes), int(kg.num_rels)
    train = np.asarray(kg.train_data, dtype=np.int64)
    extra = {"train_triples": torch.as_tensor(train, dtype=torch.long)} if model_name == "RGCN" else {}

    ckpt_p = LOCAL_CKPTS.get((ds, model_name))
    if ckpt_p is not None and ckpt_p.exists():
        c = torch.load(ckpt_p, map_location="cpu", weights_only=False)
        a = c["args"]
        model = MODELS[model_name](N, 2 * R, int(a["dim"]), **extra).to(device)
        model.load_state_dict(c["state_dict"])
        best_val = float(c.get("best_valid_mrr", -1.0))
        best_ep = -1
        src = f"ckpt:{ckpt_p.relative_to(ROOT)}"
    else:
        torch.manual_seed(seed)
        np.random.seed(seed)
        recip = np.concatenate([train, np.stack([train[:, 2], train[:, 1] + R, train[:, 0]], 1)], 0)
        recip_t = torch.as_tensor(recip, dtype=torch.long, device=device)

        model = MODELS[model_name](N, 2 * R, cfg["dim"], **extra).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])

        best = (-1.0, None, 0)
        bad = 0
        step = 0
        stop = False
        max_steps = cfg["max_steps"]
        for ep in range(1, cfg["max_epochs"] + 1):
            model.train()
            perm = torch.randperm(len(recip_t), device=device)
            for s in range(0, len(perm), cfg["batch"]):
                b = recip_t[perm[s : s + cfg["batch"]]]
                ctx = model.prepare()
                logits = model.score_all(b[:, 0], b[:, 1], ctx)
                loss = F.cross_entropy(logits, b[:, 2], label_smoothing=0.05)
                if cfg["reg"] > 0 and model.uses_n3:
                    loss = loss + cfg["reg"] * model.reg(b[:, 0], b[:, 1], b[:, 2])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                step += 1
                if max_steps and step >= max_steps:
                    stop = True
                    break
            if stop or ep % cfg["eval_every"] == 0 or ep == cfg["max_epochs"]:
                vr = full_ranks(model, valid, f_valid, R, device, batch=512)
                mrr = float((1.0 / vr).mean())
                if mrr > best[0]:
                    best = (mrr, copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()}), ep)
                    bad = 0
                else:
                    bad += 1
                    if bad >= cfg["patience"]:
                        break
            if stop:
                break
        model.load_state_dict(best[1])
        best_val = float(best[0])
        best_ep = int(best[2])
        src = f"trained(s{seed},d={cfg['dim']},lr={cfg['lr']},reg={cfg['reg']},ms={max_steps})"

    m, ranks = score_kge_on_candidates(model, cset, device)
    m.update({
        "dataset": ds,
        "model": model_name,
        "seed": seed,
        "best_valid_mrr_full": round(best_val, 4),
        "ref_table2_c4_mrr": round(cfg["ref_c4_mrr"], 4),
        "best_epoch": best_ep,
        "source": src,
        "elapsed_sec": round(time.time() - t0, 1),
    })

    del model
    torch.cuda.empty_cache()
    return m, ranks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default=",".join(DATASETS))
    ap.add_argument("--models", default=",".join(KGE_ORDER))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--skip_pop", action="store_true")
    args = ap.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ds_list = [x.strip() for x in args.datasets.split(",") if x.strip()]
    m_list = [x.strip() for x in args.models.split(",") if x.strip()]

    if not args.skip_pop:
        eval_pop(ds_list)

    cfgs = parse_winning_configs()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    out_path = RESULTS_DIR / "results_kge_ncand100.json"
    all_res = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}

    for ds in ds_list:
        print(f"\n================ {ds} ================", flush=True)
        kg = fdata.load_kg(ds)
        cset = load_candidate_set(ds)
        rng = np.random.RandomState(0)
        valid = np.asarray(kg.valid_data, dtype=np.int64)
        if len(valid) > 5000:
            valid = valid[np.sort(rng.choice(len(valid), 5000, replace=False))]
        f_valid = FilterIndex(valid, kg.total_data)

        all_res.setdefault(ds, {})
        for mname in m_list:
            if mname in all_res[ds]:
                print(f"[SKIP] {ds} {mname} already computed (MRR={all_res[ds][mname]['MRR']:.4f})", flush=True)
                continue
            cfg = cfgs[(ds, mname)]
            res, ranks = train_or_load_and_eval(ds, mname, cfg, kg, cset, valid, f_valid, device, seed=args.seed)
            all_res[ds][mname] = res
            np.save(RESULTS_DIR / f"kge_{mname}_{ds}_ranks.npy", ranks)
            out_path.write_text(json.dumps(all_res, indent=2), encoding="utf-8")
            print(
                f"[KGE {mname:8s}] {ds:18s} | MRR={res['MRR']:.4f} H@1={res['Hits@1']:.4f} "
                f"H@3={res['Hits@3']:.4f} H@10={res['Hits@10']:.4f} MR={res['MR']:.2f} "
                f"(val_full={res['best_valid_mrr_full']:.4f}, {res['elapsed_sec']}s)",
                flush=True,
            )


if __name__ == "__main__":
    main()
