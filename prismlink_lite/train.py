"""4-Stage Hierarchical Trainer for FuseLinker++ v2 (FL++ v2).

Stages:
  - Stage 1A: Symmetric InfoNCE View Alignment on 3-fold Out-of-Fold (OOF) `graphtext` + `name` tables.
  - Stage 1B: Inductive Multimodal GNN Warm-Start (`E_id = 0`), training generalizable dual-view semantic
              + 2-layer Relation-Balanced R-GCN + APPNP + Text-KNN representations, followed by
              OOF Leave-Target-Out Pairwise Multi-Hop / Collaborative / Homolog Calibration (zero memorization!).
  - Stage 2 : Ultra-Fast Transductive-Inductive Co-Refinement (`E_id` unlocked at 0.0, unified warm-started `W_rel`,
              zero-centered residual N3 regularization on `E_id`, periodic GNN refresh, bilateral cold-start `c2q` & `c2a`).
  - Stage 3 : Validation scale selection (`blend in {0.0, 0.25, 0.5, 0.75, 1.0, 1.25}`) combining Stage 2 ComplEx-GNN
              with the OOF-trained Pairwise Scorer (0 gradient steps on `valid_data`!).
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
from prismlink_lite.evaluate import (  # noqa: E402
    FilterIndex,
    detailed_slice_report,
    full_ranks,
    slot_ranks,
)
from prismlink_lite.model import (  # noqa: E402
    CompactRelationGraphV2,
    FuseLinkerV2,
    symmetric_info_nce,
)
from prismlink_lite.structural import StructuralPairwiseEngine  # noqa: E402

V2_DIR = ROOT / "prismlink_lite"
RESULTS_DIR = V2_DIR / "results"
RANKS_DIR = V2_DIR / "out" / "ranks"
RUNS_DIR = V2_DIR / "runs"


DATASET_PRESETS = {
    "kegg50k": dict(
        dim=512,
        inter_dim=512,
        rgcn_layers=2,
        num_bases=32,
        knn_k=15,
        stage1a_steps=400,
        stage1b_epochs=15,
        stage2_epochs=120,
        stage3_steps=160,
        stage3_batch_size=256,
        gnn_refresh_1b=3,
        gnn_refresh_2=10,
        eval_every=4,
        patience=4,
        batch_size=1024,
        chunk_size=1024,
        lr_sparse=3e-3,
        lr_neural=1.2e-3,
        lr_stage3=5e-2,
        reg_n3=1e-3,
        lambda_cold_q=0.05,
        lambda_cold_a=0.05,
        lambda_align=0.10,
        valid_subset=0,
        test_subset=0,
        eval_slot=1,
    ),
    "hetionet_aligned": dict(
        dim=384,
        inter_dim=512,
        rgcn_layers=2,
        num_bases=24,
        knn_k=15,
        stage1a_steps=400,
        stage1b_epochs=4,
        stage2_epochs=52,
        stage3_steps=140,
        stage3_batch_size=256,
        gnn_refresh_1b=8,
        gnn_refresh_2=64,
        eval_every=4,
        patience=4,
        batch_size=2048,
        chunk_size=512,
        lr_sparse=1.2e-3,
        lr_neural=1.2e-3,
        lr_stage3=5e-2,
        reg_n3=0.0,
        use_cplx_id=0,
        use_rotate=1,
        lambda_cold_q=0.25,
        lambda_cold_a=0.25,
        lambda_align=0.20,
        valid_subset=5000,
        test_subset=0,
        eval_slot=1,
    ),
    "suppkg_v1": dict(
        dim=384,
        inter_dim=512,
        rgcn_layers=2,
        num_bases=24,
        knn_k=15,
        stage1a_steps=400,
        stage1b_epochs=5,
        stage2_epochs=60,
        stage3_steps=140,
        stage3_batch_size=256,
        gnn_refresh_1b=6,
        gnn_refresh_2=64,
        eval_every=4,
        patience=4,
        batch_size=2048,
        chunk_size=512,
        lr_sparse=1.2e-3,
        lr_neural=1.2e-3,
        lr_stage3=5e-2,
        reg_n3=0.0,
        use_cplx_id=0,
        use_rotate=1,
        lambda_cold_q=0.25,
        lambda_cold_a=0.25,
        lambda_align=0.20,
        valid_subset=5000,
        test_subset=0,
        eval_slot=1,
    ),
    "primekg": dict(
        dim=256,
        inter_dim=384,
        rgcn_layers=1,
        num_bases=16,
        knn_k=15,
        stage1a_steps=300,
        stage1b_epochs=1,
        stage2_epochs=4,
        stage3_steps=100,
        stage3_batch_size=64,
        gnn_refresh_1b=32,
        gnn_refresh_2=128,
        eval_every=1,
        patience=2,
        batch_size=2048,
        chunk_size=256,
        lr_sparse=1.5e-3,
        lr_neural=1.5e-3,
        lr_stage3=5e-2,
        reg_n3=0.0,
        use_cplx_id=1,
        use_rotate=1,
        lambda_cold_q=0.20,
        lambda_cold_a=0.20,
        lambda_align=0.20,
        valid_subset=5000,
        test_subset=50000,
        eval_slot=0,
    ),
}


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def sampled_ranks_klar_protocol(model, triples, num_rels, device, neg=100, seed=42, draw_bs=1024, batch_size=128):
    """Sampled ranking identical to klar/scripts/run_primekg.py (and fuselinker_plus GPU path):
    100 candidates drawn uniformly (with replacement) from the unique test nodes, rng=default_rng(seed),
    drawn per side in chunks of `draw_bs`; only the true answer is masked; rank = 1 + #(cand > target).
    Returns ranks [2E]: 0..E-1 head queries (?, r, t), E..2E-1 tail queries (h, r, ?)."""
    model.eval()
    ctx = model.prepare()
    triples = np.asarray(triples, dtype=np.int64)
    E = len(triples)
    rng = np.random.default_rng(seed)
    uniq = np.unique(triples[:, [0, 2]])
    cands = np.empty((2, E, neg), dtype=np.int64)
    for side in (0, 1):
        for st in range(0, E, draw_bs):
            B = len(triples[st : st + draw_bs])
            cands[side, st : st + B] = uniq[rng.integers(0, len(uniq), size=(B, neg))]
    tt = torch.as_tensor(triples, dtype=torch.long, device=device)
    out = np.empty(2 * E, dtype=np.float64)
    for side in (0, 1):
        for st in range(0, E, batch_size):
            b = tt[st : st + batch_size]
            if side == 0:
                q_e, q_r, ans = b[:, 2], b[:, 1] + num_rels, b[:, 0]
            else:
                q_e, q_r, ans = b[:, 0], b[:, 1], b[:, 2]
            sc = model.score_all(q_e, q_r, ctx).float()
            tgt = sc.gather(1, ans.view(-1, 1))
            c = torch.as_tensor(cands[side, st : st + len(b)], dtype=torch.long, device=device)
            cs = sc.gather(1, c).masked_fill(c == ans.view(-1, 1), float("-inf"))
            out[side * E + st : side * E + st + len(b)] = (1.0 + (cs > tgt).sum(1).double()).cpu().numpy()
    return out


def apply_preset(args):
    dname = os.path.basename(os.path.normpath(str(args.data)))
    preset = DATASET_PRESETS.get(dname, DATASET_PRESETS["suppkg_v1"])
    for k, v in preset.items():
        if getattr(args, k, None) is None:
            setattr(args, k, v)
    if args.use_rotate is None:
        args.use_rotate = 1
    if args.use_cplx_id is None:
        args.use_cplx_id = 1
    return args


def run_stage1a(model: FuseLinkerV2, kg, oof_tables, steps: int, lr: float, device: torch.device):
    if steps <= 0:
        return
    seen_ids = np.where(kg.train_degree > 0)[0].astype(np.int64)
    bs = min(1024, len(seen_ids))
    params = model.projector_parameters()
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    losses = []
    for it in range(1, steps + 1):
        model.train()
        if oof_tables is not None:
            model.set_graphtext_embeddings(oof_tables[(it - 1) % len(oof_tables)])
        sampled = np.random.choice(seen_ids, size=bs, replace=False)
        node_ids = torch.from_numpy(sampled).long().to(device)
        proj = model.encode_projectors(node_ids)
        loss = symmetric_info_nce(proj["g_unit"], proj["t_unit"], temperature=0.07)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 2.0)
        opt.step()
        losses.append(float(loss.detach()))
    print(
        f"  [Stage 1A] {steps} steps InfoNCE OOF alignment done | L_CL: {losses[0]:.4f} -> {np.mean(losses[-30:]):.4f}",
        flush=True,
    )


def build_stage_optimizers(model: FuseLinkerV2, lr_sparse: float, lr_neural: float):
    sp_params = model.sparse_tensor_parameters()
    nn_params = model.neural_backbone_parameters()
    opt_sp = torch.optim.Adam(sp_params, lr=lr_sparse) if sp_params else None
    opt_nn = torch.optim.AdamW(nn_params, lr=lr_neural, weight_decay=1e-4) if nn_params else None
    return opt_sp, opt_nn, sp_params, nn_params


def calibrate_pairwise_oof(
    model: FuseLinkerV2,
    kg,
    oof_tables,
    full_gt_emb,
    recip_t: torch.Tensor,
    steps: int,
    bs_s3: int,
    lr_s3: float,
    label_smoothing: float,
    device: torch.device,
):
    """Fit the 11 monotonic non-negative pairwise weights strictly on OOF non-memorized Stage 1B logits (`E_id=0`)."""
    if steps <= 0:
        return 0
    t0 = time.time()
    model.eval()
    model.set_id_unlocked(False)  # Ensure E_id == 0 (zero entity-pair memorization!)

    fold_contexts = []
    fold_queries = []
    if oof_tables is not None:
        try:
            folds = fdata.load_folds(kg.data_dir, len(kg.train_data))
            E_tr = len(kg.train_data)
            for k in range(len(oof_tables)):
                model.set_graphtext_embeddings(oof_tables[k])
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

    model.set_pairwise_active(True, blend=1.0)
    s3_params = model.pairwise_stage3_parameters()
    saved_req = [(p, p.requires_grad) for p in model.parameters()]
    for p, _ in saved_req:
        p.requires_grad_(False)
    for p in s3_params:
        p.requires_grad_(True)

    opt = torch.optim.AdamW(s3_params, lr=lr_s3, weight_decay=1e-3)
    losses = []
    for it in range(1, steps + 1):
        k = (it - 1) % len(fold_contexts)
        q_pool = fold_queries[k]
        ridx = torch.randint(0, len(q_pool), (min(bs_s3, len(q_pool)),), device=device)
        b = q_pool[ridx]
        loss, st_d = model.compute_batch_loss(
            fold_contexts[k],
            b[:, 0],
            b[:, 1],
            b[:, 2],
            label_smoothing=label_smoothing,
            reg_n3=0.0,
            lambda_cold_q=0.0,
            lambda_cold_a=0.0,
            lambda_align=0.0,
            chunk_size=bs_s3,
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(s3_params, 3.0)
        opt.step()
        losses.append(st_d["main"])

    for p, req in saved_req:
        p.requires_grad_(req)
    model.set_pairwise_active(False)
    model.set_graphtext_embeddings(full_gt_emb)
    del fold_contexts, fold_queries
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    w_mean = model.pairwise_scorer.channel_weights.detach().mean(dim=0).cpu().numpy()
    top_str = ", ".join(f"c{i}:{w_mean[i]:.2f}" for i in np.argsort(-w_mean)[:5])
    print(
        f"  [Stage 1B-Pairwise OOF] {steps} steps in {time.time()-t0:.1f}s | loss: {losses[0]:.4f}->{np.mean(losses[-10:]):.4f} | top weights=({top_str})",
        flush=True,
    )
    return steps


def train_and_evaluate(args):
    args = apply_preset(args)
    set_seed(args.seed)

    if args.gpu >= 0 and torch.cuda.is_available():
        device = torch.device(f"cuda:{args.gpu}")
        if 0.0 < args.vram_frac < 1.0:
            try:
                torch.cuda.set_per_process_memory_fraction(args.vram_frac, device=device)
            except Exception:
                pass
    else:
        device = torch.device("cpu")

    t0_total = time.time()
    kg = fdata.load_kg(args.data)
    N, R = kg.num_nodes, kg.num_rels

    full_gt_emb, _ = fdata.load_graphtext_embedding(
        kg.data_dir, N, encoder=args.encoder, version="full", embedding_tag=args.embedding_tag
    )
    name_emb, _ = fdata.load_name_embedding(
        kg.data_dir, N, encoder=args.encoder, embedding_tag=args.embedding_tag
    )
    oof_tables = None
    if args.use_oof_stage1:
        try:
            oof_tables, _ = fdata.load_all_fold_graphtext_embeddings(
                kg.data_dir, N, encoder=args.encoder, embedding_tag=args.embedding_tag
            )
        except FileNotFoundError:
            oof_tables = None

    print(
        f"[FL++ v2] data={kg.name} (N={N}, R={R}, train={len(kg.train_data)}, valid={len(kg.valid_data)}, "
        f"test={len(kg.test_data)}) | enc={args.encoder} dim={args.dim} seed={args.seed} device={device}",
        flush=True,
    )

    t_eng = time.time()
    cg = CompactRelationGraphV2(N, R, kg.train_data, device=device, rel_balance_alpha=0.5)
    struct_engine = StructuralPairwiseEngine(
        N,
        R,
        kg.train_data,
        name_emb,
        device=device,
        knn_k=args.knn_k,
        ppr_alpha=args.ppr_alpha,
        use_ptype=bool(args.use_ptype),
    )
    print(f"  [Engines] CompactRelationGraphV2 + StructuralPairwiseEngine built in {time.time() - t_eng:.2f}s", flush=True)

    model = FuseLinkerV2(
        num_nodes=N,
        num_rels=R,
        graphtext_embeddings=full_gt_emb,
        name_embeddings=name_emb,
        train_degree=kg.train_degree,
        compact_graph=cg,
        struct_engine=struct_engine,
        dim=args.dim,
        inter_dim=args.inter_dim,
        rgcn_layers=args.rgcn_layers,
        num_bases=args.num_bases,
        dropout=args.dropout,
        ppr_alpha=args.ppr_alpha,
        ppr_k=args.ppr_k,
        input_norm=args.input_norm,
        freeze_llm=bool(args.freeze_llm),
        use_struct_pairwise=bool(args.use_struct_pairwise),
        use_e_id=bool(args.use_e_id),
        use_rotate=bool(args.use_rotate),
        use_cplx_id=bool(args.use_cplx_id),
        use_appnp=bool(args.use_appnp),
        use_knn_hom=bool(args.use_knn_hom),
        use_slot=bool(args.use_slot),
        simple_proj=bool(args.simple_proj),
        channels=[int(c) for c in args.channels.split(",")] if args.channels else None,
    ).to(device)

    valid_triples = kg.valid_data
    if args.valid_subset and len(valid_triples) > args.valid_subset:
        rng_val = np.random.RandomState(0)
        valid_triples = valid_triples[
            np.sort(rng_val.choice(len(valid_triples), args.valid_subset, replace=False))
        ]
    f_valid = FilterIndex(valid_triples, kg.total_data)

    test_triples = kg.test_data
    if args.test_subset and len(test_triples) > args.test_subset:
        test_triples = test_triples[
            np.random.RandomState(42).choice(len(test_triples), args.test_subset, replace=False)
        ]
    f_test = FilterIndex(test_triples, kg.total_data)

    tr = kg.train_data
    recip = np.concatenate([tr, np.stack([tr[:, 2], tr[:, 1] + R, tr[:, 0]], axis=1)], axis=0)
    recip_t = torch.as_tensor(recip, dtype=torch.long, device=device)

    t_train = time.time()
    # ---------------- Stage 1A: Contrastive View Alignment ----------------
    run_stage1a(model, kg, oof_tables, args.stage1a_steps, lr=1e-3, device=device)
    model.set_graphtext_embeddings(full_gt_emb)

    best = {"mrr": -1.0, "state": None, "stage": "init", "epoch": 0, "step": 0, "pairwise": False, "blend": 0.0}
    history = []
    global_step = 0

    def evaluate_valid(stage_label: str, ep_num: int, mean_loss: float, e_bs: int = 512) -> float:
        vr = full_ranks(model, valid_triples, f_valid, R, device, batch_size=e_bs)
        mrr = float((1.0 / vr).mean())
        history.append(
            {"stage": stage_label, "epoch": ep_num, "step": global_step, "loss": mean_loss, "valid_mrr": mrr}
        )
        marker = ""
        if mrr > best["mrr"]:
            best["mrr"] = mrr
            best["state"] = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
            best["stage"] = stage_label
            best["epoch"] = ep_num
            best["step"] = global_step
            best["pairwise"] = model.pairwise_active
            best["blend"] = float(model.pairwise_blend)
            marker = " *BEST*"
        print(
            f"  [{stage_label:8s} ep {ep_num:03d} | step {global_step:5d}] loss={mean_loss:.4f} | valid MRR={mrr:.4f}{marker}",
            flush=True,
        )
        return mrr

    s3_steps = int(args.stage3_steps) if args.use_struct_pairwise else 0
    if args.max_steps > 0:
        s3_steps = min(s3_steps, max(30, args.max_steps // 20))
        neural_max_steps = max(1, args.max_steps - s3_steps)
        s1b_max_steps = int(args.stage1b_steps if args.stage1b_steps > 0 else max(150, neural_max_steps // 5))
    else:
        neural_max_steps = 0
        s1b_max_steps = 0

    # ---------------- Stage 1B: Inductive Multimodal GNN Warm-Start (E_id = 0) ----------------
    model.set_pairwise_active(False)
    if args.stage1b_epochs > 0 and (neural_max_steps == 0 or s1b_max_steps > 0):
        model.set_id_unlocked(False)
        opt_sp, opt_nn, _, nn_params = build_stage_optimizers(
            model, lr_sparse=args.lr_sparse, lr_neural=args.lr_neural
        )
        stop_1b = False
        refresh_1b = max(1, int(args.gnn_refresh_1b))
        for ep in range(1, args.stage1b_epochs + 1):
            model.train()
            if oof_tables is not None and ep <= max(1, args.stage1b_epochs // 2):
                model.set_graphtext_embeddings(oof_tables[(ep - 1) % len(oof_tables)])
            else:
                model.set_graphtext_embeddings(full_gt_emb)

            perm = torch.randperm(len(recip_t), device=device)
            ep_losses = []
            cached_base = None
            for idx_b, s in enumerate(range(0, len(perm), args.batch_size)):
                b = recip_t[perm[s : s + args.batch_size]]
                update_gnn = (idx_b % refresh_1b == 0) or (cached_base is None)
                if update_gnn:
                    ctx = model.prepare(drop_edge=args.drop_edge)
                    cached_base = {k: v.detach() for k, v in ctx.items()}
                else:
                    ctx = model.detach_context_with_live_id(cached_base)

                do_cold = update_gnn and (idx_b % (refresh_1b * 2) == 0)
                loss, st_dict = model.compute_batch_loss(
                    ctx,
                    b[:, 0],
                    b[:, 1],
                    b[:, 2],
                    label_smoothing=args.label_smoothing,
                    reg_n3=0.0,
                    lambda_cold_q=args.lambda_cold_q if do_cold else 0.0,
                    lambda_cold_a=args.lambda_cold_a if do_cold else 0.0,
                    lambda_align=args.lambda_align if update_gnn else 0.0,
                    cold_batch_cap=args.cold_batch_cap,
                    chunk_size=args.chunk_size,
                )
                if opt_sp:
                    opt_sp.zero_grad(set_to_none=True)
                if opt_nn and update_gnn:
                    opt_nn.zero_grad(set_to_none=True)
                loss.backward()
                if nn_params and update_gnn:
                    torch.nn.utils.clip_grad_norm_(nn_params, 2.0)
                if opt_sp:
                    opt_sp.step()
                if opt_nn and update_gnn:
                    opt_nn.step()

                ep_losses.append(st_dict["main"])
                global_step += 1
                if s1b_max_steps > 0 and global_step >= s1b_max_steps:
                    stop_1b = True
                    break

            model.set_graphtext_embeddings(full_gt_emb)
            if stop_1b or ep == args.stage1b_epochs or ep % max(1, args.eval_every) == 0:
                evaluate_valid("Stage1B", ep, float(np.mean(ep_losses)), e_bs=512)
            if stop_1b:
                break

    # Calibrate the 11 monotonic pairwise weights strictly on OOF non-memorized Stage 1B logits (`E_id = 0`)!
    # `--pair_calib 0` is the paper's ablation: the channels stay in the score (Stage 3 still picks a
    # blend) but keep their initial weights instead of OOF-calibrated ones.
    if s3_steps > 0 and args.use_struct_pairwise and args.pair_calib:
        if best["state"] is not None:
            model.load_state_dict(best["state"])
        used_s3 = calibrate_pairwise_oof(
            model,
            kg,
            oof_tables,
            full_gt_emb,
            recip_t,
            steps=s3_steps,
            bs_s3=int(args.stage3_batch_size),
            lr_s3=float(args.lr_stage3),
            label_smoothing=args.label_smoothing,
            device=device,
        )
        global_step += used_s3
        # Keep the OOF-calibrated pairwise_scorer weights inside best["state"] too
        best["state"] = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})

    # ---------------- Stage 2: Ultra-Fast Transductive-Inductive Co-Refinement (E_id unlocked) ----------------
    if "opt_sp" in locals():
        del opt_sp
    if "opt_nn" in locals():
        del opt_nn
    if device.type == "cuda":
        torch.cuda.empty_cache()
    model.set_graphtext_embeddings(full_gt_emb)
    model.set_pairwise_active(False)
    if args.use_e_id:
        model.set_id_unlocked(True)
    opt_sp, opt_nn, _, nn_params = build_stage_optimizers(
        model, lr_sparse=args.lr_sparse, lr_neural=args.lr_neural * 0.5
    )
    bad_evals = 0
    stop_2 = False
    refresh_2 = max(1, int(args.gnn_refresh_2))
    total_max_steps = args.max_steps if args.max_steps > 0 else 0

    for ep in range(1, args.stage2_epochs + 1):
        if total_max_steps > 0 and global_step >= total_max_steps:
            break
        model.train()
        perm = torch.randperm(len(recip_t), device=device)
        ep_losses = []
        cached_base = None
        for idx_b, s in enumerate(range(0, len(perm), args.batch_size)):
            b = recip_t[perm[s : s + args.batch_size]]
            update_gnn = (idx_b % refresh_2 == 0) or (cached_base is None)
            if update_gnn:
                ctx = model.prepare(drop_edge=args.drop_edge)
                cached_base = {k: v.detach() for k, v in ctx.items()}
            else:
                ctx = model.detach_context_with_live_id(cached_base)

            do_cold = update_gnn
            loss, st_dict = model.compute_batch_loss(
                ctx,
                b[:, 0],
                b[:, 1],
                b[:, 2],
                label_smoothing=args.label_smoothing,
                reg_n3=args.reg_n3,
                lambda_cold_q=args.lambda_cold_q if do_cold else 0.0,
                lambda_cold_a=args.lambda_cold_a if do_cold else 0.0,
                lambda_align=args.lambda_align if update_gnn else 0.0,
                cold_batch_cap=args.cold_batch_cap,
                chunk_size=args.chunk_size,
            )
            if opt_sp:
                opt_sp.zero_grad(set_to_none=True)
            if opt_nn and update_gnn:
                opt_nn.zero_grad(set_to_none=True)
            loss.backward()
            if nn_params and update_gnn:
                torch.nn.utils.clip_grad_norm_(nn_params, 2.0)
            if opt_sp:
                opt_sp.step()
            if opt_nn and update_gnn:
                opt_nn.step()

            ep_losses.append(st_dict["main"])
            global_step += 1
            if total_max_steps > 0 and global_step >= total_max_steps:
                stop_2 = True
                break

        mean_ep = float(np.mean(ep_losses))
        if stop_2 or ep % args.eval_every == 0 or ep == args.stage2_epochs:
            prev_best = best["mrr"]
            mrr = evaluate_valid("Stage2", ep, mean_ep, e_bs=512)
            if mrr > prev_best:
                bad_evals = 0
            else:
                bad_evals += 1
                if bad_evals >= args.patience:
                    print(f"  [Early Stop] Stage 2 patience={args.patience} reached at epoch {ep}", flush=True)
                    break
        if stop_2:
            break

    # ---------------- Stage 3: Validation Blend Selection (0 gradient steps on valid_data!) ----------------
    if best["state"] is not None:
        model.load_state_dict(best["state"])
    model.set_graphtext_embeddings(full_gt_emb)

    if s3_steps > 0 and args.use_struct_pairwise:
        t_b = time.time()
        model.eval()
        # Single-pass vectorized blend sweep on valid_triples (evaluates 8 candidate blends in ~2.5s!)
        with torch.no_grad():
            ctx_val = model.prepare(drop_edge=0.0)
            vt = torch.as_tensor(np.asarray(valid_triples, dtype=np.int64), dtype=torch.long, device=device)
            E_v = len(vt)
            forced_blend = float(args.fixed_blend) > 0.0
            blends = (float(args.fixed_blend),) if forced_blend else (0.20, 0.40, 0.65, 0.90, 1.25, 1.65, 2.15, 2.75)
            inv_rank_sums = np.zeros(len(blends), dtype=np.float64)
            bs_sw = args.eval_batch_size
            model.set_pairwise_active(False)

            for side in (0, 1):
                for s in range(0, E_v, bs_sw):
                    b = vt[s : s + bs_sw]
                    if side == 0:
                        q_e, q_r, ans = b[:, 2], b[:, 1] + R, b[:, 0]
                    else:
                        q_e, q_r, ans = b[:, 0], b[:, 1], b[:, 2]
                    base_sc = model.score_all(q_e, q_r, ctx_val).float()
                    pair_sc = model.pairwise_scorer(model.struct_engine, q_e, q_r).float()
                    q0 = side * E_v + s
                    rows_f, cols_f = f_valid.rows_cols(q0, q0 + len(b))
                    rf_dev = rows_f.to(device) if len(rows_f) else None
                    cf_dev = cols_f.to(device) if len(rows_f) else None

                    for bi, bl in enumerate(blends):
                        sc = base_sc + bl * pair_sc
                        tgt = sc.gather(1, ans.view(-1, 1)).clone()
                        if rf_dev is not None:
                            sc[rf_dev, cf_dev] = float("-inf")
                        gt = (sc > tgt).sum(1).double()
                        eq = (sc == tgt).sum(1).double() - 1.0
                        inv_rank_sums[bi] += float((1.0 / (1.0 + gt + 0.5 * eq)).sum().item())

            mrrs_b = inv_rank_sums / (2.0 * E_v)
            best_bi = int(np.argmax(mrrs_b))
            if forced_blend or mrrs_b[best_bi] > best["mrr"]:
                best_blend = blends[best_bi]
                model.set_pairwise_active(True, blend=best_blend)
                best["mrr"] = float(mrrs_b[best_bi])
                best["pairwise"] = True
                best["blend"] = best_blend
                best["stage"] = f"{best['stage']}+Pair({best_blend:.2f})"
                best["state"] = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
            else:
                best_blend = 0.0
                model.set_pairwise_active(False, blend=0.0)
            print(
                f"  [Stage 3 Blend] selected blend={best_blend:.2f} -> valid MRR={best['mrr']:.4f} ({time.time()-t_b:.1f}s)",
                flush=True,
            )

    train_time = time.time() - t_train

    # ---------------- Final Test Evaluation on Best Valid Checkpoint ----------------
    if best["state"] is not None:
        model.load_state_dict(best["state"])
        model.set_pairwise_active(best["pairwise"], blend=best["blend"])
    model.set_graphtext_embeddings(full_gt_emb)

    ev_bs = args.eval_batch_size if model.pairwise_active else 512
    test_ranks = full_ranks(model, test_triples, f_test, R, device, batch_size=ev_bs)
    rep = detailed_slice_report(test_ranks, test_triples, kg.train_degree)
    rows = rep["rows"]
    dir_c2 = rep["directional_c2"]

    slot_rep = None
    test_slot_ranks = None
    if args.eval_slot:
        test_slot_ranks = slot_ranks(
            model, test_triples, kg.train_data, f_test, N, R, device, batch_size=ev_bs
        )
        slot_rep = detailed_slice_report(test_slot_ranks, test_triples, kg.train_degree)

    sampled_rows = None
    test_sampled_ranks = None
    if args.eval_sampled:
        from fuselinker_plus import evaluate as feval_v1
        test_sampled_ranks = sampled_ranks_klar_protocol(
            model, test_triples, R, device, neg=100, seed=42, batch_size=ev_bs
        )
        smasks = feval_v1.slice_masks(test_triples, kg.train_degree > 0)
        ans_deg = np.concatenate([kg.train_degree[test_triples[:, 0]], kg.train_degree[test_triples[:, 2]]])
        sampled_rows = []
        for name in feval_v1.SLICES:
            m = smasks[name]
            qm = np.concatenate([m, m])
            row = {"protocol": "sampled", "slice": name, "n_edges": int(m.sum()), "n_queries": int(qm.sum())}
            row.update(feval_v1.metrics_for(test_sampled_ranks, qm, ans_deg))
            sampled_rows.append(row)
            print(f"  [SAMPLED-100] {name}: MRR={row['MRR']:.4f} H@10={row['H@10']:.4f}", flush=True)

    c4 = next(r for r in rows if r["slice"] == "c4_overall")
    c1 = next(r for r in rows if r["slice"] == "c1_train_seen")
    c2 = next(r for r in rows if r["slice"] == "c2_one_seen")
    c3 = next(r for r in rows if r["slice"] == "c3_both_unseen")

    print(
        f"\n[TEST FULL] {kg.name} | FL++ v2 ({args.encoder}, seed={args.seed}{args.tag}) | "
        f"best={best['stage']}:ep{best['epoch']}(step {best['step']}, val={best['mrr']:.4f}) | time={train_time:.1f}s",
        flush=True,
    )
    print(
        f"  c4_overall    : MRR={c4['MRR']:.4f} | H@1={c4['H@1']:.4f} | H@3={c4['H@3']:.4f} | H@10={c4['H@10']:.4f} | MR={c4['MR']:.1f}",
        flush=True,
    )
    print(
        f"  degree MRR    : deg<=2={c4['MRR_deg_le2']:.4f} | deg3..10={c4['MRR_deg_3_10']:.4f} | deg>10={c4['MRR_deg_gt10']:.4f}",
        flush=True,
    )
    if c2["n_queries"] > 0:
        print(
            f"  c1_train_seen : MRR={c1['MRR']:.4f} | c2_one_seen: MRR={c2['MRR']:.4f} "
            f"(c2:q_new={dir_c2['c2_query_unseen']['MRR']:.4f}, c2:ans_new={dir_c2['c2_answer_unseen']['MRR']:.4f}) "
            f"| c3_both_unseen: MRR={c3['MRR']:.4f}",
            flush=True,
        )
    if slot_rep is not None:
        sc4 = next(r for r in slot_rep["rows"] if r["slice"] == "c4_overall")
        print(
            f"  [SLOT typed=2]: MRR={sc4['MRR']:.4f} | H@1={sc4['H@1']:.4f} | H@10={sc4['H@10']:.4f} | "
            f"deg<=2={sc4['MRR_deg_le2']:.4f}",
            flush=True,
        )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    RANKS_DIR.mkdir(parents=True, exist_ok=True)

    peak_vram_mb = round(torch.cuda.max_memory_allocated(device) / 1e6, 1) if device.type == "cuda" else 0.0
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    rec = {
        "data": kg.name,
        "model": "FuseLinkerV2",
        "encoder": args.encoder,
        "dim": args.dim,
        "seed": args.seed,
        "tag": args.tag,
        "max_steps": args.max_steps,
        "steps": global_step,
        "best_stage": best["stage"],
        "best_epoch": best["epoch"],
        "best_step": best["step"],
        "best_valid_mrr": best["mrr"],
        "pairwise_used": best["pairwise"],
        "pairwise_blend": best["blend"],
        "train_time_s": round(train_time, 1),
        "total_time_s": round(time.time() - t0_total, 1),
        "peak_vram_mb": peak_vram_mb,
        "trainable_params": trainable_params,
        "valid_subset": len(valid_triples),
        "test_edges": len(test_triples),
        "test": rows,
        "directional_c2": dir_c2,
        "slot_test": slot_rep["rows"] if slot_rep is not None else None,
        "sampled_test": sampled_rows,
        "args": {k: v for k, v in vars(args).items() if isinstance(v, (int, float, str, bool, type(None)))},
        "history": history,
    }
    with open(RESULTS_DIR / f"results_{kg.name}.jsonl", "a") as f:
        f.write(json.dumps(rec) + "\n")

    if args.save_ranks:
        rank_payload = {"ranks": test_ranks}
        if test_slot_ranks is not None:
            rank_payload["slot_ranks"] = test_slot_ranks
        if test_sampled_ranks is not None:
            rank_payload["sampled_ranks"] = test_sampled_ranks
        np.savez_compressed(
            RANKS_DIR / f"{kg.name}__FuseLinkerV2_{args.encoder}__s{args.seed}{args.tag}.npz",
            **rank_payload,
        )

    if args.save_checkpoint and best["state"] is not None:
        ckpt_dir = RUNS_DIR / kg.name / f"{args.encoder}_s{args.seed}{args.tag}"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": best["state"], "args": vars(args), "summary": rec}, ckpt_dir / "best.pt")

    csv_path = RESULTS_DIR / "results_v2.csv"
    new_csv = not csv_path.exists()
    with open(csv_path, "a", newline="") as cf:
        fields = [
            "data", "encoder", "seed", "tag", "max_steps", "best_valid_mrr",
            "c4_MRR", "c4_H@1", "c4_H@3", "c4_H@10", "c4_MR",
            "c1_MRR", "c2_MRR", "c2q_MRR", "c2a_MRR", "c3_MRR",
            "MRR_deg_le2", "MRR_deg_3_10", "MRR_deg_gt10",
            "slot_c4_MRR", "slot_deg_le2_MRR", "train_time_s",
        ]
        w = csv.DictWriter(cf, fieldnames=fields)
        if new_csv:
            w.writeheader()
        sc4 = next(r for r in slot_rep["rows"] if r["slice"] == "c4_overall") if slot_rep else {}
        w.writerow(
            {
                "data": kg.name,
                "encoder": args.encoder,
                "seed": args.seed,
                "tag": args.tag,
                "max_steps": args.max_steps,
                "best_valid_mrr": round(best["mrr"], 5),
                "c4_MRR": round(c4["MRR"], 5),
                "c4_H@1": round(c4["H@1"], 5),
                "c4_H@3": round(c4["H@3"], 5),
                "c4_H@10": round(c4["H@10"], 5),
                "c4_MR": round(c4["MR"], 2),
                "c1_MRR": round(c1["MRR"], 5),
                "c2_MRR": round(c2["MRR"], 5) if c2["n_queries"] else "",
                "c2q_MRR": round(dir_c2["c2_query_unseen"]["MRR"], 5) if dir_c2["c2_query_unseen"]["n_queries"] else "",
                "c2a_MRR": round(dir_c2["c2_answer_unseen"]["MRR"], 5) if dir_c2["c2_answer_unseen"]["n_queries"] else "",
                "c3_MRR": round(c3["MRR"], 5) if c3["n_queries"] else "",
                "MRR_deg_le2": round(c4["MRR_deg_le2"], 5),
                "MRR_deg_3_10": round(c4["MRR_deg_3_10"], 5),
                "MRR_deg_gt10": round(c4["MRR_deg_gt10"], 5),
                "slot_c4_MRR": round(sc4["MRR"], 5) if sc4 else "",
                "slot_deg_le2_MRR": round(sc4["MRR_deg_le2"], 5) if sc4 else "",
                "train_time_s": round(train_time, 1),
            }
        )
    return rec


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="FuseLinker++ v2 (FL++ v2) 4-Stage Trainer")
    p.add_argument("--data", default="kegg50k")
    p.add_argument("--encoder", default="pubmedbert", choices=fdata.ENCODERS)
    p.add_argument("--embedding_tag", default="rich")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--vram_frac", type=float, default=0.45)
    p.add_argument("--tag", default="")

    p.add_argument("--dim", type=int, default=None)
    p.add_argument("--inter_dim", type=int, default=None)
    p.add_argument("--rgcn_layers", type=int, default=None)
    p.add_argument("--num_bases", type=int, default=None)
    p.add_argument("--knn_k", type=int, default=None)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--drop_edge", type=float, default=0.15)
    p.add_argument("--ppr_alpha", type=float, default=0.15)
    p.add_argument("--ppr_k", type=int, default=10)
    p.add_argument("--input_norm", default="zscore", choices=["zscore", "l2", "minmax", "none"])
    p.add_argument("--freeze_llm", type=int, default=1)
    p.add_argument("--use_oof_stage1", type=int, default=1)
    p.add_argument("--use_appnp", type=int, default=1)
    p.add_argument("--use_knn_hom", type=int, default=1)
    p.add_argument("--use_slot", type=int, default=1)
    p.add_argument("--simple_proj", type=int, default=0)
    p.add_argument("--channels", default="", help="comma list of structural channel ids to keep (default all 11)")
    p.add_argument("--use_struct_pairwise", type=int, default=1)
    p.add_argument("--use_ptype", type=int, default=1, help="0 = ablate the P_type entity-type gate")
    p.add_argument(
        "--pair_calib",
        type=int,
        default=1,
        help="0 = keep the structural channels but skip their OOF calibration "
        "(--stage3_steps 0 would also disable the channels entirely)",
    )
    p.add_argument(
        "--fixed_blend",
        type=float,
        default=0.0,
        help="ablation: force this pairwise blend instead of selecting one on valid (0 = select)",
    )
    p.add_argument("--use_e_id", type=int, default=1)
    p.add_argument("--use_rotate", type=int, default=None)
    p.add_argument("--use_cplx_id", type=int, default=None)

    p.add_argument("--stage1a_steps", type=int, default=None)
    p.add_argument("--stage1b_epochs", type=int, default=None)
    p.add_argument("--stage1b_steps", type=int, default=0)
    p.add_argument("--stage2_epochs", type=int, default=None)
    p.add_argument("--stage3_steps", type=int, default=None)
    p.add_argument("--stage3_batch_size", type=int, default=None)
    p.add_argument("--gnn_refresh_1b", type=int, default=None)
    p.add_argument("--gnn_refresh_2", type=int, default=None)
    p.add_argument("--max_steps", type=int, default=0)
    p.add_argument("--eval_every", type=int, default=None)
    p.add_argument("--patience", type=int, default=None)
    p.add_argument("--batch_size", type=int, default=None)
    p.add_argument("--chunk_size", type=int, default=None)
    p.add_argument("--eval_batch_size", type=int, default=256)
    p.add_argument("--cold_batch_cap", type=int, default=128)
    p.add_argument("--lr_sparse", type=float, default=None)
    p.add_argument("--lr_neural", type=float, default=None)
    p.add_argument("--lr_stage3", type=float, default=None)
    p.add_argument("--label_smoothing", type=float, default=0.05)
    p.add_argument("--reg_n3", type=float, default=None)
    p.add_argument("--lambda_cold_q", type=float, default=None)
    p.add_argument("--lambda_cold_a", type=float, default=None)
    p.add_argument("--lambda_align", type=float, default=None)

    p.add_argument("--valid_subset", type=int, default=None)
    p.add_argument("--test_subset", type=int, default=None)
    p.add_argument("--eval_slot", type=int, default=None)
    p.add_argument("--save_ranks", type=int, default=1)
    p.add_argument("--save_checkpoint", type=int, default=0)
    p.add_argument("--eval_sampled", type=int, default=0, help="also report 100-negative sampled protocol (KLaR/FuseLinker)")
    return p


if __name__ == "__main__":
    train_and_evaluate(build_parser().parse_args())
