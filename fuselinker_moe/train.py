"""Clean 2-Step Trainer for FuseLinker-MoE.

Step 1: Single End-to-End Neural MoE Training (Inductive Sem-ComplEx + Transductive RotatE
        + Query-Conditioned Router + Bilateral Cold-Start). No Stage 1A or Stage 1B-a.
Step 2: Compact 4-Channel Path Expert Calibration on OOF non-memorized logits +
        Validation MoE Blend Selection (0 gradient steps on valid/test).
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fuselinker_plus import data as fdata  # noqa: E402
from fuselinker_plus.evaluate import _known_index  # noqa: E402
from fuselinker_v2.evaluate import FilterIndex, detailed_slice_report, full_ranks  # noqa: E402
from fuselinker_moe.model import FuseLinkerMoE, RelationGraph  # noqa: E402
from fuselinker_moe.path_expert import CompactPathEngine  # noqa: E402

MOE_DIR = ROOT / "fuselinker_moe"
RESULTS_DIR = MOE_DIR / "results"
RANKS_DIR = MOE_DIR / "out" / "ranks"

DATASET_PRESETS = {
    "kegg50k": dict(
        dim=512, rgcn_layers=2, num_bases=32, epochs=120, eval_every=4, patience=5,
        batch_size=1024, chunk_size=1024, gnn_refresh=8, lr_sparse=3e-3, lr_neural=1.2e-3,
        lambda_cold=0.10, path_steps=160, path_batch_size=256, valid_subset=0, test_subset=0,
    ),
    "hetionet_aligned": dict(
        dim=384, rgcn_layers=2, num_bases=24, epochs=52, eval_every=4, patience=4,
        batch_size=2048, chunk_size=512, gnn_refresh=32, lr_sparse=1.2e-3, lr_neural=1.2e-3,
        lambda_cold=0.40, path_steps=140, path_batch_size=128, valid_subset=5000, test_subset=0,
    ),
    "suppkg_v1": dict(
        dim=384, rgcn_layers=2, num_bases=24, epochs=60, eval_every=4, patience=4,
        batch_size=1024, chunk_size=128, gnn_refresh=32, lr_sparse=1.2e-3, lr_neural=1.2e-3,
        lambda_cold=0.30, path_steps=140, path_batch_size=64, valid_subset=5000, test_subset=0,
    ),
    "primekg": dict(
        dim=256, rgcn_layers=1, num_bases=16, epochs=4, eval_every=1, patience=2,
        batch_size=2048, chunk_size=128, gnn_refresh=64, lr_sparse=3e-3, lr_neural=2e-3,
        lambda_cold=0.30, path_steps=80, path_batch_size=64, valid_subset=5000, test_subset=50000,
    ),
}


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def apply_preset(args):
    dname = os.path.basename(os.path.normpath(str(args.data)))
    preset = DATASET_PRESETS.get(dname, DATASET_PRESETS["suppkg_v1"])
    for k, v in preset.items():
        if getattr(args, k, None) is None:
            setattr(args, k, v)
    return args


def calibrate_path_expert_oof(
    model: FuseLinkerMoE,
    kg,
    oof_tables,
    fold_has_deg,
    full_gt_emb,
    recip_t: torch.Tensor,
    steps: int,
    bs: int,
    lr: float,
    device: torch.device,
):
    """Fit the 4 Path Expert channel weights on OOF non-memorized logits (E_rot bypassed)."""
    if steps <= 0:
        return
    t0 = time.time()
    model.eval()
    fold_contexts, fold_queries = [], []
    if oof_tables is not None:
        try:
            folds = fdata.load_folds(kg.data_dir, len(kg.train_data))
            E_tr = len(kg.train_data)
            for k in range(len(oof_tables)):
                f_hd = fold_has_deg[k] if fold_has_deg is not None else None
                model.set_graphtext_embeddings(oof_tables[k], fold_has_deg=f_hd)
                with torch.no_grad():
                    ctx_k = {key: val.detach() for key, val in model.prepare(drop_edge=0.0).items()}
                idx_f = np.where(folds == k)[0]
                idx_recip = np.concatenate([idx_f, idx_f + E_tr])
                fold_contexts.append(ctx_k)
                fold_queries.append(recip_t[torch.from_numpy(idx_recip).long().to(device)])
        except Exception:
            fold_contexts.clear()
            fold_queries.clear()

    if not fold_contexts:
        model.set_graphtext_embeddings(full_gt_emb)
        with torch.no_grad():
            fold_contexts = [{key: val.detach() for key, val in model.prepare(drop_edge=0.0).items()}]
        fold_queries = [recip_t]

    model.set_path_active(True, blend=1.0)
    p_params = model.path_parameters()
    saved_req = [(p, p.requires_grad) for p in model.parameters()]
    for p, _ in saved_req:
        p.requires_grad_(False)
    for p in p_params:
        p.requires_grad_(True)

    opt = torch.optim.AdamW(p_params, lr=lr, weight_decay=1e-3)
    losses = []
    for it in range(1, steps + 1):
        k = (it - 1) % len(fold_contexts)
        q_pool = fold_queries[k]
        ridx = torch.randint(0, len(q_pool), (min(bs, len(q_pool)),), device=device)
        b = q_pool[ridx]
        loss, st = model.compute_batch_loss(
            fold_contexts[k],
            b[:, 0],
            b[:, 1],
            b[:, 2],
            lambda_cold=0.0,
            lambda_bal=0.0,
            chunk_size=bs,
            bypass_e_rot=True,
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(p_params, 3.0)
        opt.step()
        losses.append(st["main"])

    for p, req in saved_req:
        p.requires_grad_(req)
    model.set_path_active(False)
    model.set_graphtext_embeddings(full_gt_emb)
    w_mean = model.path_scorer.channel_weights.detach().mean(dim=0).cpu().numpy()
    ch_names = ("aa2", "ppr", "collab", "txthom")
    w_str = ", ".join(f"{n}:{w_mean[i]:.2f}" for i, n in enumerate(ch_names))
    print(f"  [Step 2a Path-OOF] {steps} steps in {time.time()-t0:.1f}s | loss {losses[0]:.4f}->{np.mean(losses[-10:]):.4f} | weights=({w_str})", flush=True)


def train_and_evaluate(args):
    args = apply_preset(args)
    set_seed(args.seed)

    device = torch.device(f"cuda:{args.gpu}") if (args.gpu >= 0 and torch.cuda.is_available()) else torch.device("cpu")
    if device.type == "cuda" and 0.0 < args.vram_frac < 1.0:
        try:
            torch.cuda.set_per_process_memory_fraction(args.vram_frac, device=device)
        except Exception:
            pass

    t0_total = time.time()
    kg = fdata.load_kg(args.data)
    N, R = kg.num_nodes, kg.num_rels

    full_gt_emb, _ = fdata.load_graphtext_embedding(kg.data_dir, N, encoder=args.encoder, version="full", embedding_tag="rich")
    name_emb, _ = fdata.load_name_embedding(kg.data_dir, N, encoder=args.encoder, embedding_tag="rich")
    oof_tables = None
    if args.use_oof:
        try:
            oof_tables, _ = fdata.load_all_fold_graphtext_embeddings(kg.data_dir, N, encoder=args.encoder, embedding_tag="rich")
        except FileNotFoundError:
            oof_tables = None

    print(f"[FL-MoE] data={kg.name} (N={N}, R={R}) | enc={args.encoder} dim={args.dim} seed={args.seed} dev={device}", flush=True)

    rg = RelationGraph(N, R, kg.train_data, device=device)
    model = FuseLinkerMoE(
        num_nodes=N,
        num_rels=R,
        graphtext_embeddings=full_gt_emb,
        name_embeddings=name_emb,
        train_degree=kg.train_degree,
        rel_graph=rg,
        path_engine=None,
        dim=args.dim,
        rgcn_layers=args.rgcn_layers,
        num_bases=args.num_bases,
        dropout=args.dropout,
        use_ind_expert=bool(args.use_ind_expert),
        use_rotate_expert=bool(args.use_rotate_expert),
        fixed_router=bool(args.fixed_router),
        router_min=float(args.router_min),
        homolog_impute=bool(args.homolog_impute),
    ).to(device)

    valid_triples = kg.valid_data
    if args.valid_subset and len(valid_triples) > args.valid_subset:
        rng_val = np.random.RandomState(0)
        valid_triples = valid_triples[np.sort(rng_val.choice(len(valid_triples), args.valid_subset, replace=False))]
    f_valid = FilterIndex(valid_triples, kg.total_data)

    test_triples = kg.test_data
    if args.test_subset and len(test_triples) > args.test_subset:
        test_triples = test_triples[np.random.RandomState(42).choice(len(test_triples), args.test_subset, replace=False)]
    f_test = FilterIndex(test_triples, kg.total_data)

    tr = kg.train_data
    E_tr = len(tr)
    recip = np.concatenate([tr, np.stack([tr[:, 2], tr[:, 1] + R, tr[:, 0]], axis=1)], axis=0)
    recip_t = torch.as_tensor(recip, dtype=torch.long, device=device)

    fold_recip, fold_has_deg = None, None
    if oof_tables is not None:
        try:
            folds_arr = fdata.load_folds(kg.data_dir, E_tr)
            fold_recip, fold_has_deg = [], []
            for k in range(len(oof_tables)):
                is_fk = folds_arr == k
                idx_f = np.where(is_fk)[0]
                idx_r = np.concatenate([idx_f, idx_f + E_tr])
                fold_recip.append(recip_t[torch.from_numpy(idx_r).long().to(device)])
                deg_ctx = fdata.train_degrees(tr[~is_fk], N)
                fold_has_deg.append(torch.from_numpy((deg_ctx > 0).astype(np.float32)).view(-1, 1).to(device))
        except Exception:
            fold_recip, fold_has_deg = None, None

    # ---------------- Step 1: Single End-to-End Neural MoE Training ----------------
    t_train = time.time()
    opt_sp = torch.optim.Adam(model.sparse_parameters(), lr=args.lr_sparse)
    opt_nn = torch.optim.AdamW(model.neural_parameters(), lr=args.lr_neural, weight_decay=1e-4)

    best = {"mrr": -1.0, "state": None, "epoch": 0, "step": 0, "blend": 0.0}
    global_step = 0
    bad_evals = 0
    refresh = max(1, int(args.gnn_refresh))
    cold_refresh = min(refresh, 8)
    cold_scale = float(cold_refresh) / float(refresh)
    p_steps = int(args.path_steps) if (args.use_path_expert and args.path_steps > 0) else 0
    if args.max_steps > 0:
        p_steps = min(p_steps, max(60, args.max_steps // 20)) if p_steps > 0 else 0
        max_steps = max(1, int(args.max_steps) - p_steps)
    else:
        max_steps = 0

    for ep in range(1, args.epochs + 1):
        if max_steps > 0 and global_step >= max_steps:
            break
        model.train()
        ep_losses = []
        stop_early = False

        if oof_tables is not None and fold_recip is not None and bool(args.strict_step1_oof):
            # Interleave refresh-sized fold blocks so batches stay IID across folds with 0 extra GNN forwards
            n_f = len(oof_tables)
            block_elems = refresh * args.batch_size
            fold_perms = [
                fold_recip[k][torch.randperm(len(fold_recip[k]), device=device)] for k in range(n_f)
            ]
            max_blocks = max((len(fp) + block_elems - 1) // block_elems for fp in fold_perms)
            fold_schedule = []
            for blk_i in range(max_blocks):
                st_i = blk_i * block_elems
                ed_i = st_i + block_elems
                for j in range(n_f):
                    kf = (ep - 1 + j) % n_f
                    if st_i < len(fold_perms[kf]):
                        fold_schedule.append((kf, fold_perms[kf][st_i:ed_i], False))
        elif oof_tables is not None:
            k_ep = (ep - 1) % len(oof_tables)
            fold_schedule = [(k_ep, recip_t, True)]
        else:
            fold_schedule = [(-1, recip_t, True)]

        for k_fold, q_pool_ep, do_perm in fold_schedule:
            if k_fold >= 0:
                f_hd = fold_has_deg[k_fold] if (fold_has_deg is not None and bool(args.strict_step1_oof)) else None
                model.set_graphtext_embeddings(oof_tables[k_fold], fold_has_deg=f_hd)
            else:
                model.set_graphtext_embeddings(full_gt_emb)

            perm = torch.randperm(len(q_pool_ep), device=device) if do_perm else None
            cached_base = None
            for idx_b, s in enumerate(range(0, len(q_pool_ep), args.batch_size)):
                b = q_pool_ep[perm[s : s + args.batch_size]] if perm is not None else q_pool_ep[s : s + args.batch_size]
                update_gnn = (idx_b % refresh == 0) or (cached_base is None)
                update_cold = update_gnn or (idx_b % cold_refresh == 0)
                if update_gnn:
                    ctx = model.prepare(drop_edge=args.drop_edge)
                    cached_base = {k: v.detach() for k, v in ctx.items()}
                else:
                    ctx = model.detach_context_with_live_id(cached_base)

                eff_cold = (args.lambda_cold if refresh == cold_refresh else args.lambda_cold * cold_scale) if update_cold else 0.0
                loss, st = model.compute_batch_loss(
                    ctx,
                    b[:, 0],
                    b[:, 1],
                    b[:, 2],
                    lambda_cold=eff_cold,
                    lambda_bal=args.lambda_bal if update_gnn else 0.0,
                    cold_batch_cap=args.cold_batch_cap,
                    chunk_size=args.chunk_size,
                    detach_router=not update_gnn,
                )
                opt_sp.zero_grad(set_to_none=True)
                if update_gnn:
                    opt_nn.zero_grad(set_to_none=True)
                loss.backward()
                if update_gnn:
                    torch.nn.utils.clip_grad_norm_(model.neural_parameters(), 2.0)
                opt_sp.step()
                if update_gnn:
                    opt_nn.step()

                ep_losses.append(st["main"])
                global_step += 1
                if max_steps > 0 and global_step >= max_steps:
                    stop_early = True
                    break
            if stop_early:
                break

        if stop_early or ep % args.eval_every == 0 or ep == args.epochs:
            model.set_graphtext_embeddings(full_gt_emb)
            vr = full_ranks(model, valid_triples, f_valid, R, device, batch_size=args.eval_batch_size)
            mrr = float((1.0 / vr).mean())
            mark = ""
            if mrr > best["mrr"]:
                best["mrr"] = mrr
                best["state"] = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
                best["epoch"] = ep
                best["step"] = global_step
                bad_evals = 0
                mark = " *BEST*"
            else:
                bad_evals += 1
            with torch.no_grad():
                seen_ids = torch.where(model.has_deg.view(-1) > 0)[0]
                pi_s = model.router_probs(seen_ids[:512], torch.zeros(min(512, len(seen_ids)), dtype=torch.long, device=device)).mean(0)
            print(f"  [Neural MoE ep {ep:03d} | step {global_step:5d}] loss={np.mean(ep_losses):.4f} | valid={mrr:.4f} | pi=({pi_s[0]:.2f},{pi_s[1]:.2f}){mark}", flush=True)
            if bad_evals >= args.patience:
                print(f"  [Early Stop] patience={args.patience} at ep {ep}", flush=True)
                break
        if stop_early:
            break

    # ---------------- Step 2: Path Expert OOF Calibration + Valid Blend ----------------
    del opt_sp, opt_nn
    if device.type == "cuda":
        torch.cuda.empty_cache()
    if best["state"] is not None:
        model.load_state_dict(best["state"])
    model.set_graphtext_embeddings(full_gt_emb)

    if args.use_path_expert:
        model.path_engine = CompactPathEngine(
            N, R, kg.train_data, name_emb, device=device, use_ptype=bool(args.use_ptype)
        )
        if p_steps > 0:
            calibrate_path_expert_oof(
                model, kg, oof_tables, fold_has_deg, full_gt_emb, recip_t,
                steps=p_steps, bs=args.path_batch_size, lr=5e-2, device=device,
            )
        t_b = time.time()
        model.eval()
        with torch.no_grad():
            ctx_val = model.prepare(drop_edge=0.0)
            vt = torch.as_tensor(np.asarray(valid_triples, dtype=np.int64), dtype=torch.long, device=device)
            E_v = len(vt)
            blends = (0.20, 0.40, 0.65, 0.90, 1.25, 1.65, 2.15, 2.75, 3.50, 4.50)
            inv_rank_sums = np.zeros(len(blends), dtype=np.float64)
            model.set_path_active(False)
            for side in (0, 1):
                for s in range(0, E_v, args.eval_batch_size):
                    b = vt[s : s + args.eval_batch_size]
                    q_e, q_r, ans = (b[:, 2], b[:, 1] + R, b[:, 0]) if side == 0 else (b[:, 0], b[:, 1], b[:, 2])
                    base_sc = model.score_all(q_e, q_r, ctx=ctx_val).float()
                    path_sc = model.path_scorer(model.path_engine, q_e, q_r).float()
                    q0 = side * E_v + s
                    rows_f, cols_f = f_valid.rows_cols(q0, q0 + len(b))
                    rf = rows_f.to(device) if len(rows_f) else None
                    cf = cols_f.to(device) if len(rows_f) else None
                    for bi, bl in enumerate(blends):
                        sc = base_sc + bl * path_sc
                        tgt = sc.gather(1, ans.view(-1, 1)).clone()
                        if rf is not None:
                            sc[rf, cf] = float("-inf")
                        gt = (sc > tgt).sum(1).double()
                        eq = (sc == tgt).sum(1).double() - 1.0
                        inv_rank_sums[bi] += float((1.0 / (1.0 + gt + 0.5 * eq)).sum().item())
            mrrs_b = inv_rank_sums / (2.0 * E_v)
            best_bi = int(np.argmax(mrrs_b))
            if mrrs_b[best_bi] > best["mrr"]:
                best["blend"] = float(blends[best_bi])
                best["mrr"] = float(mrrs_b[best_bi])
                model.set_path_active(True, blend=best["blend"])
                best["state"] = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
            else:
                model.set_path_active(False, blend=0.0)
            print(f"  [Step 2b MoE Blend] blend={best['blend']:.2f} -> valid MRR={best['mrr']:.4f} ({time.time()-t_b:.1f}s)", flush=True)

    train_time = time.time() - t_train
    model.load_state_dict(best["state"])
    model.set_path_active(best["blend"] > 0.0, blend=best["blend"])
    model.set_graphtext_embeddings(full_gt_emb)
    if device.type == "cuda":
        torch.cuda.empty_cache()

    @torch.no_grad()
    def sampled_ranks_moe(model, triples, total_data, R, device, neg_k=100, seed=0, batch_size=256):
        """1-indexed filtered sampled ranking (neg_k candidates per query), matching fuselinker_plus."""
        triples = np.asarray(triples, dtype=np.int64)
        E = len(triples)
        if E == 0:
            return np.empty(0, dtype=np.float64)
        rng = np.random.default_rng(seed)
        uniq_nodes = np.unique(triples[:, [0, 2]])
        use_filter = (E <= 25_000 and len(total_data) <= 500_000)
        tails_map, heads_map = _known_index(total_data) if use_filter else (None, None)
        out = np.empty(2 * E, dtype=np.float64)
        model.eval()
        with torch.no_grad():
            ctx = model.prepare(drop_edge=0.0)
            for side in (0, 1):
                for s in range(0, E, batch_size):
                    b = triples[s : s + batch_size]
                    B = len(b)
                    bt = torch.as_tensor(b, dtype=torch.long, device=device)
                    q_e, q_r, ans = (bt[:, 2], bt[:, 1] + R, bt[:, 0]) if side == 0 else (bt[:, 0], bt[:, 1], bt[:, 2])
                    sc = model.score_all(q_e, q_r, ctx=ctx).double()
                    tgt = sc.gather(1, ans.view(-1, 1))
                    cands_np = uniq_nodes[rng.integers(0, len(uniq_nodes), size=(B, neg_k))]
                    cands_t = torch.as_tensor(cands_np, dtype=torch.long, device=device)
                    cand_sc = sc.gather(1, cands_t)
                    cand_sc = cand_sc.masked_fill(cands_t == ans.unsqueeze(1), float("-inf"))
                    if use_filter:
                        q_np = b[:, 2] if side == 0 else b[:, 0]
                        r_np = b[:, 1]
                        tbl = heads_map if side == 0 else tails_map
                        for row_i in range(B):
                            known_list = tbl.get((int(r_np[row_i]), int(q_np[row_i])) if side == 0 else (int(q_np[row_i]), int(r_np[row_i])))
                            if known_list:
                                known_set = set(known_list)
                                mask_k = np.fromiter((int(c) in known_set for c in cands_np[row_i]), dtype=bool, count=neg_k)
                                if mask_k.any():
                                    cand_sc[row_i, torch.as_tensor(mask_k, device=device)] = float("-inf")
                    gt = (cand_sc > tgt).sum(1).double()
                    eq = (cand_sc == tgt).sum(1).double()
                    out[side * E + s : side * E + s + B] = (1.0 + gt + 0.5 * eq).cpu().numpy()
        return out

    test_ranks = full_ranks(model, test_triples, f_test, R, device, batch_size=args.eval_batch_size)
    rep = detailed_slice_report(test_ranks, test_triples, kg.train_degree)
    rows = rep["rows"]
    dir_c2 = rep["directional_c2"]
    c4 = next(r for r in rows if r["slice"] == "c4_overall")
    c1 = next(r for r in rows if r["slice"] == "c1_train_seen")
    c2 = next(r for r in rows if r["slice"] == "c2_one_seen")
    c3 = next(r for r in rows if r["slice"] == "c3_both_unseen")

    print(f"\n[TEST FULL] {kg.name} | FL-MoE ({args.encoder}, seed={args.seed}{args.tag}) | ep{best['epoch']} blend={best['blend']:.2f} val={best['mrr']:.4f} | time={train_time:.1f}s", flush=True)
    print(f"  c4_overall: MRR={c4['MRR']:.4f} | H@1={c4['H@1']:.4f} | H@3={c4['H@3']:.4f} | H@10={c4['H@10']:.4f} | MR={c4['MR']:.1f}", flush=True)
    print(f"  degree MRR: deg<=2={c4['MRR_deg_le2']:.4f} | deg3..10={c4['MRR_deg_3_10']:.4f} | deg>10={c4['MRR_deg_gt10']:.4f}", flush=True)
    if c2["n_queries"] > 0:
        print(f"  c1={c1['MRR']:.4f} | c2={c2['MRR']:.4f} (c2q={dir_c2['c2_query_unseen']['MRR']:.4f}, c2a={dir_c2['c2_answer_unseen']['MRR']:.4f}) | c3={c3['MRR']:.4f}", flush=True)

    test_sampled_rep = None
    if getattr(args, "eval_sampled", 0):
        s_ranks = sampled_ranks_moe(
            model, test_triples, kg.total_data, R, device,
            neg_k=100, seed=0, batch_size=args.eval_batch_size,
        )
        test_sampled_rep = detailed_slice_report(s_ranks, test_triples, kg.train_degree)
        sc4 = next(r for r in test_sampled_rep["rows"] if r["slice"] == "c4_overall")
        sc1 = next(r for r in test_sampled_rep["rows"] if r["slice"] == "c1_train_seen")
        sc2 = next(r for r in test_sampled_rep["rows"] if r["slice"] == "c2_one_seen")
        sc3 = next(r for r in test_sampled_rep["rows"] if r["slice"] == "c3_both_unseen")
        print(
            f"[TEST SAMPLED-100] c4={sc4['MRR']:.4f} H@10={sc4['H@10']:.4f} | c1={sc1['MRR']:.4f} c2={sc2['MRR']:.4f} c3={sc3['MRR']:.4f}",
            flush=True,
        )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    peak_vram_mb = round(torch.cuda.max_memory_allocated(device) / 1e6, 1) if device.type == "cuda" else 0.0
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    rec = {
        "data": kg.name, "model": "FuseLinkerMoE", "encoder": args.encoder, "seed": args.seed, "tag": args.tag,
        "best_epoch": best["epoch"], "best_valid_mrr": best["mrr"], "path_blend": best["blend"],
        "train_time_s": round(train_time, 1), "total_time_s": round(time.time() - t0_total, 1),
        "peak_vram_mb": peak_vram_mb, "trainable_params": trainable_params,
        "test": rows, "directional_c2": dir_c2,
    }
    if test_sampled_rep is not None:
        rec["test_sampled"] = test_sampled_rep["rows"]
        rec["directional_c2_sampled"] = test_sampled_rep["directional_c2"]
    with open(RESULTS_DIR / f"results_{kg.name}.jsonl", "a") as f:
        f.write(json.dumps(rec) + "\n")
    if getattr(args, "save_ranks", 1):
        RANKS_DIR.mkdir(parents=True, exist_ok=True)
        rank_payload = {"ranks": test_ranks}
        if test_sampled_rep is not None:
            rank_payload["sampled_ranks"] = s_ranks
        np.savez_compressed(
            RANKS_DIR / f"{kg.name}__FLMoE_{args.encoder}__s{args.seed}{args.tag}.npz",
            **rank_payload,
        )
    if args.save_ckpt:
        ckpt_p = Path(args.save_ckpt)
        ckpt_p.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "args": vars(args),
                "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "summary": {
                    "best_epoch": best["epoch"],
                    "best_valid_mrr": best["mrr"],
                    "path_blend": best["blend"],
                    "test_c4_mrr": c4["MRR"],
                },
            },
            ckpt_p,
        )
        print(f"  [Saved CKPT] {ckpt_p}", flush=True)
    return rec


def build_parser():
    p = argparse.ArgumentParser(description="FuseLinker-MoE 2-Step Trainer")
    p.add_argument("--data", default="kegg50k")
    p.add_argument("--encoder", default="pubmedbert", choices=fdata.ENCODERS)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--vram_frac", type=float, default=0.0)
    p.add_argument("--tag", default="")
    p.add_argument("--dim", type=int, default=None)
    p.add_argument("--rgcn_layers", type=int, default=None)
    p.add_argument("--num_bases", type=int, default=None)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--drop_edge", type=float, default=0.15)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--max_steps", type=int, default=0)
    p.add_argument("--eval_every", type=int, default=None)
    p.add_argument("--patience", type=int, default=None)
    p.add_argument("--batch_size", type=int, default=None)
    p.add_argument("--chunk_size", type=int, default=None)
    p.add_argument("--eval_batch_size", type=int, default=256)
    p.add_argument("--cold_batch_cap", type=int, default=128)
    p.add_argument("--gnn_refresh", type=int, default=None)
    p.add_argument("--lr_sparse", type=float, default=None)
    p.add_argument("--lr_neural", type=float, default=None)
    p.add_argument("--lambda_cold", type=float, default=None)
    p.add_argument("--lambda_bal", type=float, default=0.25)
    p.add_argument("--router_min", type=float, default=0.30)
    p.add_argument("--homolog_impute", type=int, default=1)
    p.add_argument("--strict_step1_oof", type=int, default=0)
    p.add_argument("--use_path_expert", type=int, default=1)
    p.add_argument("--use_ind_expert", type=int, default=1)
    p.add_argument("--use_rotate_expert", type=int, default=1)
    p.add_argument("--fixed_router", type=int, default=0)
    p.add_argument("--use_oof", type=int, default=1)
    p.add_argument("--use_ptype", type=int, default=1)
    p.add_argument("--path_steps", type=int, default=None)
    p.add_argument("--path_batch_size", type=int, default=None)
    p.add_argument("--valid_subset", type=int, default=None)
    p.add_argument("--test_subset", type=int, default=None)
    p.add_argument("--save_ckpt", default="")
    p.add_argument("--save_ranks", type=int, default=1)
    p.add_argument("--eval_sampled", type=int, default=0)
    return p


if __name__ == "__main__":
    train_and_evaluate(build_parser().parse_args())
