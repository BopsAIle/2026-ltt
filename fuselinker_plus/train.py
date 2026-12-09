"""Task 4 - 3-Stage Hierarchical Training for FuseLinker+ (and B0 baseline) -> results.csv.

Supports both explicit per-stage CLI calls:
  1. Stage 1A: --stage stage1a --iterations 800
  2. Stage 1B: --stage stage1b --stage1a_checkpoint <path> --iterations 1200
  3. Stage 2 : --stage stage2  --stage1b_checkpoint <path> --iterations 4000
and automatic multi-stage execution via `--config <preset>` (with `--stage auto`).
"""
from __future__ import annotations

import argparse
import copy
import csv
import fcntl
import json
import math
import os
import random
import sys
import time

import dgl
import numpy as np
import torch

from fuselinker_plus import data as fdata
from fuselinker_plus import evaluate as fevaluate
from fuselinker_plus.fl_common import DEFAULT_RESULTS_CSV, DEFAULT_RUNS_DIR, myutils, orig_model
from fuselinker_plus.model import CompactRelationGraph, FuseLinkerPlus, resolve_bdd_bases

# ---------------------------------------------------------------- Task 5 ablation presets (10 configs)
_PLUS_BASE = dict(
    model="plus",
    input_fusion="gate",
    w=0.5,
    use_ppr=1,
    branch_mode="parallel",
    branch_fusion="mlp",
    mask_head="relation",
    lambda_cl=1.0,
    lambda_mask=1.0,
)

CONFIGS = {
    "B0": dict(model="original", stages=("stage2",), use_ppr=0),
    "B1": dict(_PLUS_BASE, stages=("stage2",), input_fusion="fixed", w=0.5, use_ppr=0),
    "+gate": dict(_PLUS_BASE, stages=("stage2",), input_fusion="gate", use_ppr=0),
    "+ppr": dict(_PLUS_BASE, stages=("stage2",), input_fusion="gate", use_ppr=1),
    "stage1a-only": dict(_PLUS_BASE, stages=("stage1a", "stage2")),
    "stage1b-only": dict(_PLUS_BASE, stages=("stage1b", "stage2")),
    "full-3stage": dict(_PLUS_BASE, stages=("stage1a", "stage1b", "stage2")),
    "alt-joint": dict(_PLUS_BASE, stages=("joint",)),
    "alt-serial": dict(_PLUS_BASE, stages=("stage1a", "stage1b", "stage2"), branch_mode="serial"),
    "alt-gate": dict(_PLUS_BASE, stages=("stage1a", "stage1b", "stage2"), branch_fusion="gate"),
    "full-3stage_oof": dict(_PLUS_BASE, stages=("stage1a", "stage1b", "stage2"), graphtext_version="oof"),
    "alt-gate_oof": dict(_PLUS_BASE, stages=("stage1a", "stage1b", "stage2"), branch_fusion="gate", graphtext_version="oof"),
    "only-text": dict(_PLUS_BASE, stages=("stage2",), input_fusion="fixed", w=1.0, use_ppr=0),
    "only-graphtext": dict(_PLUS_BASE, stages=("stage2",), input_fusion="fixed", w=0.0, use_ppr=0),
    "no-gnn": dict(_PLUS_BASE, stages=("stage2",), use_ppr=0, num_hidden_layers=0, residual=0),
    "only-ppr": dict(_PLUS_BASE, stages=("stage2",), use_ppr=1, branch_mode="ppr_only"),
    "no-residual": dict(_PLUS_BASE, stages=("stage1a", "stage1b", "stage2"), branch_fusion="gate", residual=0),
    "stage1a-only_oof": dict(_PLUS_BASE, stages=("stage1a", "stage2"), branch_fusion="gate", graphtext_version="oof"),
    "no-gnn_oof": dict(_PLUS_BASE, stages=("stage2",), use_ppr=0, num_hidden_layers=0, residual=0, graphtext_version="oof"),
    "only-ppr_oof": dict(_PLUS_BASE, stages=("stage2",), use_ppr=1, branch_mode="ppr_only", graphtext_version="oof"),
    "stage1a-only_gate": dict(_PLUS_BASE, stages=("stage1a", "stage2"), branch_fusion="gate"),
    "stage1b-only_gate_oof": dict(_PLUS_BASE, stages=("stage1b", "stage2"), branch_fusion="gate", graphtext_version="oof"),
    "alt-gate_hybrid": dict(
        _PLUS_BASE,
        stages=("stage1a", "stage1b", "stage2"),
        branch_fusion="gate",
        graphtext_version="oof",
        stage2_graphtext_version="full",
    ),
    "full-3stage_hybrid": dict(
        _PLUS_BASE,
        stages=("stage1a", "stage1b", "stage2"),
        graphtext_version="oof",
        stage2_graphtext_version="full",
    ),
    "stage1a-only_hybrid": dict(
        _PLUS_BASE,
        stages=("stage1a", "stage2"),
        branch_fusion="gate",
        graphtext_version="oof",
        stage2_graphtext_version="full",
    ),
    "no-residual_hybrid": dict(
        _PLUS_BASE,
        stages=("stage1a", "stage1b", "stage2"),
        branch_fusion="gate",
        residual=0,
        graphtext_version="oof",
        stage2_graphtext_version="full",
    ),
    # Section 13.5: Best proposed model presets
    "best": dict(
        _PLUS_BASE,
        stages=("stage1a", "stage1b", "stage2"),
        branch_fusion="gate",
        graphtext_version="oof",
        stage2_graphtext_version="full",
    ),
    "alt-gate_hybrid_best": dict(
        _PLUS_BASE,
        stages=("stage1a", "stage1b", "stage2"),
        branch_fusion="gate",
        graphtext_version="oof",
        stage2_graphtext_version="full",
    ),
    "alt-gate_hybrid_iter1b300": dict(
        _PLUS_BASE,
        stages=("stage1a", "stage1b", "stage2"),
        branch_fusion="gate",
        graphtext_version="oof",
        stage2_graphtext_version="full",
        iterations_stage1b=300,
    ),
    "alt-gate_hybrid_iter1b600": dict(
        _PLUS_BASE,
        stages=("stage1a", "stage1b", "stage2"),
        branch_fusion="gate",
        graphtext_version="oof",
        stage2_graphtext_version="full",
        iterations_stage1b=600,
    ),
    # ---------------------------------------------------------------- FuseLinker++ 5-Module Ablation Presets (8 core configs)
    # Module 1: Input Views & Degree-Aware Gate
    "ablation_no_deg_gate": dict(
        _PLUS_BASE,
        stages=("stage1a", "stage1b", "stage2"),
        branch_fusion="gate",
        graphtext_version="oof",
        stage2_graphtext_version="full",
        input_fusion="fixed",
        w=0.5,
        use_deg_gate=0,
        full_1vsall=1,
    ),
    "ablation_no_freeze": dict(
        _PLUS_BASE,
        stages=("stage1a", "stage1b", "stage2"),
        branch_fusion="gate",
        graphtext_version="oof",
        stage2_graphtext_version="full",
        no_freeze=True,
        freeze=False,
        full_1vsall=1,
    ),
    # Module 2: Degree-Masked Structural Residual
    "ablation_no_struct_emb": dict(
        _PLUS_BASE,
        stages=("stage1a", "stage1b", "stage2"),
        branch_fusion="gate",
        graphtext_version="oof",
        stage2_graphtext_version="full",
        use_struct_emb=0,
        full_1vsall=1,
    ),
    # Module 3: Dual Graph Branches & Relation-Balanced Norm
    "ablation_no_ppr": dict(
        _PLUS_BASE,
        stages=("stage1a", "stage1b", "stage2"),
        branch_fusion="gate",
        graphtext_version="oof",
        stage2_graphtext_version="full",
        use_ppr=0,
        full_1vsall=1,
    ),
    "ablation_no_rgcn": dict(
        _PLUS_BASE,
        stages=("stage1a", "stage1b", "stage2"),
        branch_fusion="gate",
        graphtext_version="oof",
        stage2_graphtext_version="full",
        use_ppr=1,
        branch_mode="ppr_only",
        full_1vsall=1,
    ),
    "ablation_no_rel_balance": dict(
        _PLUS_BASE,
        stages=("stage1a", "stage1b", "stage2"),
        branch_fusion="gate",
        graphtext_version="oof",
        stage2_graphtext_version="full",
        rel_balance_alpha=0.0,
        full_1vsall=1,
    ),
    # Module 4: Branch Fusion Gate & Residual
    "ablation_no_branch_gate": dict(
        _PLUS_BASE,
        stages=("stage1a", "stage1b", "stage2"),
        branch_fusion="mlp",
        residual=0,
        graphtext_version="oof",
        stage2_graphtext_version="full",
        full_1vsall=1,
    ),
    # Module 5: Bilateral Cold-Start Inductive Loss (with Stage 1A kept)
    "ablation_no_cold_loss": dict(
        _PLUS_BASE,
        stages=("stage1a", "stage1b", "stage2"),
        branch_fusion="gate",
        graphtext_version="oof",
        stage2_graphtext_version="full",
        lambda_cold=0.0,
        lambda_align_cold=0.0,
        full_1vsall=1,
    ),
    "ablation_no_cold_start": dict(
        _PLUS_BASE,
        stages=("stage2",),
        branch_fusion="gate",
        graphtext_version="oof",
        stage2_graphtext_version="full",
        lambda_cold=0.0,
        lambda_align_cold=0.0,
        full_1vsall=1,
    ),
    # Module 6: 3-Stage Hierarchical Training (Stage 1A, Stage 1B, Stage 2, Joint)
    "ablation_stage2_only": dict(
        _PLUS_BASE,
        stages=("stage2",),
        branch_fusion="gate",
        graphtext_version="oof",
        stage2_graphtext_version="full",
        full_1vsall=1,
    ),
    "ablation_stage1b_only": dict(
        _PLUS_BASE,
        stages=("stage1b", "stage2"),
        branch_fusion="gate",
        graphtext_version="oof",
        stage2_graphtext_version="full",
        run_stage1b_mask=1,
        full_1vsall=1,
    ),
    "ablation_stage1a_1b_mask": dict(
        _PLUS_BASE,
        stages=("stage1a", "stage1b", "stage2"),
        branch_fusion="gate",
        graphtext_version="oof",
        stage2_graphtext_version="full",
        run_stage1b_mask=1,
        full_1vsall=1,
    ),
    "ablation_joint": dict(
        _PLUS_BASE,
        stages=("joint",),
        branch_fusion="gate",
        graphtext_version="oof",
        stage2_graphtext_version="full",
        full_1vsall=1,
    ),
}

FUSELINKER_PP_ABLATIONS = (
    "ablation_no_deg_gate",
    "ablation_no_freeze",
    "ablation_no_struct_emb",
    "ablation_no_ppr",
    "ablation_no_rgcn",
    "ablation_no_rel_balance",
    "ablation_no_branch_gate",
    "ablation_no_cold_loss",
    "ablation_no_cold_start",
    "ablation_stage2_only",
    "ablation_stage1b_only",
    "ablation_stage1a_1b_mask",
    "ablation_joint",
)

# ---------------------------------------------------------------- Section 13.5 Optimal Hyper-parameters
BEST_DATASET_CONFIGS = {
    "kegg50k": {
        "iterations_stage1a": 800,
        "iterations_stage1b": 300,
        "iterations_stage2": 3500,
        "graph_batch_size": 250,
        "run_suffix": "_iter1b300",
    },
    "suppkg_v1": {
        "iterations_stage1a": 1500,
        "iterations_stage1b": 600,
        "iterations_stage2": 2200,
        "graph_batch_size": 2000,
        "run_suffix": "_iter1b600",
    },
    "hetionet_aligned": {
        "iterations_stage1a": 1000,
        "iterations_stage1b": 600,
        "iterations_stage2": 2500,
        "graph_batch_size": 2000,
        "run_suffix": "_iter1b600",
    },
    "primekg": {
        "iterations_stage1a": 1000,
        "iterations_stage1b": 600,
        "iterations_stage2": 2500,
        "graph_batch_size": 2000,
        "epochs_1vsall": 6,
        "batch_size_1vsall": 2048,
        "max_steps_per_epoch_1vsall": 100,
        "lr_1vsall": 0.002,
        "eval_batch_size": 1024,
        "max_test_eval": 50000,
        "run_suffix": "_iter1b600",
    },
}
ABLATION_ORDER = list(CONFIGS)

RESULT_FIELDS = [
    "dataset",
    "config",
    "encoder",
    "graphtext_file",
    "name_file",
    "seed",
    "protocol",
    "slice",
    "n_edges",
    "n_queries",
    "MR",
    "MRR",
    "H@1",
    "H@3",
    "H@10",
    "MRR_deg_le2",
    "MRR_deg_3_10",
    "MRR_deg_gt10",
    "H1_deg_le2",
    "H1_deg_3_10",
    "H1_deg_gt10",
    "best_iteration",
    "elapsed_time",
    "valid_MRR_best",
    "gamma_all",
    "gamma_deg_le2",
    "gamma_deg_3_10",
    "gamma_deg_gt10",
    "beta_all",
    "beta_deg_le2",
    "beta_deg_3_10",
    "beta_deg_gt10",
    "dm_train_eval",
    "dm_valid_eval",
    "iterations",
    "run_dir",
]


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    dgl.seed(seed)


class Tee:
    def __init__(self, path):
        self.f = open(path, "a", buffering=1)

    def __call__(self, *msg):
        line = " ".join(str(m) for m in msg)
        print(line, flush=True)
        self.f.write(line + "\n")

    def close(self):
        if self.f and not self.f.closed:
            self.f.close()


def apply_config(args):
    if args.config == "custom":
        args.model = getattr(args, "model", "plus")
        if args.stage == "auto":
            args.stages = ("stage1a", "stage1b", "stage2")
        else:
            args.stages = (args.stage,)
        return args
    preset = CONFIGS[args.config]
    args.model = preset.get("model", "plus")
    for k, v in preset.items():
        if k != "stages":
            setattr(args, k, v)
    if args.stage == "auto":
        args.stages = preset["stages"]
    else:
        args.stages = (args.stage,)

    # Auto-tune best configuration parameters according to Section 13.5
    if args.config in ("best", "alt-gate_hybrid_best") or args.config in FUSELINKER_PP_ABLATIONS:
        dset_defaults = BEST_DATASET_CONFIGS.get(getattr(args, "data", None), {})
        raw_cmd = " ".join(sys.argv)
        for param, val in dset_defaults.items():
            if param == "run_suffix" and args.config in FUSELINKER_PP_ABLATIONS:
                continue
            cli_flag = f"--{param}"
            if cli_flag not in raw_cmd:
                setattr(args, param, val)

    # Enable Full-Graph 1-vs-All + Bilateral Cold-Start Inductive mode for heterogeneous KGs
    if (
        args.config
        in (
            "best",
            "alt-gate_hybrid",
            "alt-gate_hybrid_best",
            "alt-gate_hybrid_iter1b300",
            "alt-gate_hybrid_iter1b600",
        )
        or args.config in FUSELINKER_PP_ABLATIONS
    ):
        dname = os.path.basename(os.path.normpath(str(getattr(args, "data", ""))))
        raw_cmd = " ".join(sys.argv)
        if dname in ("suppkg_v1", "hetionet_aligned", "primekg") or args.config in FUSELINKER_PP_ABLATIONS:
            if "--full_1vsall" not in raw_cmd:
                args.full_1vsall = 1
            if getattr(args, "no_freeze", False):
                args.freeze = False
            elif "--freeze" not in raw_cmd and getattr(args, "full_1vsall", 0):
                args.freeze = True
            if args.config in FUSELINKER_PP_ABLATIONS and "--save_checkpoints" not in raw_cmd:
                args.save_checkpoints = 0

    return args


def stage_iterations(args, stage_name):
    """Resolve iteration count for a given stage."""
    if args.iterations is not None:
        # If running a single explicit stage (or 1-stage config), --iterations overrides directly
        if len(args.stages) == 1:
            return int(args.iterations)
    if stage_name == "stage1a":
        return int(args.iterations_stage1a)
    if stage_name == "stage1b":
        return int(args.iterations_stage1b)
    if stage_name in ("stage2", "joint"):
        return int(args.iterations if args.iterations is not None else args.iterations_stage2)
    raise ValueError(f"Unknown stage {stage_name!r}")


# ---------------------------------------------------------------- models & eval context
def build_model(args, kg, graphtext_emb, name_emb):
    if args.model == "original":
        # B0: original LinkPredict. Ensure num_bases divides n_hidden for RelGraphConv 'bdd'
        bases = resolve_bdd_bases(args.n_hidden, args.num_bases)
        return orig_model.LinkPredict(
            kg.num_nodes,
            args.n_hidden,
            kg.num_rels,
            num_bases=-1 if bases is None else bases,
            num_hidden_layers=args.num_hidden_layers,
            dropout=args.dropout,
            use_cuda=True,
            regularization_param=args.reg_param,
            pretrained_text_embeddings=name_emb,
            pretrained_domain_embeddings=graphtext_emb,
            freeze=args.freeze,
            w=args.w,
        )
    m = FuseLinkerPlus(kg.num_nodes, kg.num_rels, graphtext_emb, name_emb, args)
    m.set_train_degrees(kg.train_degree)
    return m


class EvalContext:
    """Everything evaluation needs: the full train graph (never valid/test edges)."""

    def __init__(
        self,
        kg,
        device,
        need_ppr,
        full_graphtext_emb=None,
        oof_folds=None,
        oof_tables=None,
        need_compact=False,
        rel_balance_alpha=0.5,
    ):
        cache = getattr(kg, "_eval_ctx_cache", None)
        if cache is None:
            cache = {}
            kg._eval_ctx_cache = cache
        dev_key = str(device)
        if need_compact:
            self.graph, self.rel, self.norm = None, None, None
        else:
            if ("dgl", dev_key) not in cache:
                g, rel, norm = fdata.build_train_graph(kg.num_nodes, kg.num_rels, kg.train_data)
                cache[("dgl", dev_key)] = (g.to(device), rel.to(device), norm.to(device))
            self.graph, self.rel, self.norm = cache[("dgl", dev_key)]

        if need_ppr:
            if ("ppr", dev_key) not in cache:
                ppr = fdata.PPRAdjacency(kg.num_nodes, kg.train_data, device)
                cache[("ppr", dev_key)] = (ppr, ppr.adjacency())
            self.ppr, self.ppr_full = cache[("ppr", dev_key)]
        else:
            self.ppr, self.ppr_full = None, None

        if "known" not in cache:
            cache["known"] = fevaluate._known_index(kg.total_data)
        self.known = cache["known"]

        self.full_graphtext_emb = full_graphtext_emb
        self.oof_folds = oof_folds
        self.oof_tables = oof_tables
        if need_compact:
            ckey = ("compact", dev_key, float(rel_balance_alpha))
            if ckey not in cache:
                cache[ckey] = CompactRelationGraph(
                    kg.num_nodes,
                    kg.num_rels,
                    kg.train_data,
                    device,
                    rel_balance_alpha=rel_balance_alpha,
                )
            self.compact_graph = cache[ckey]
        else:
            self.compact_graph = None


def embed_all(model, args, ctx, device, num_nodes):
    """[N, d] embeddings on the full train graph + gamma [N, d], beta [N, d] or None."""
    model.eval()
    with torch.no_grad():
        if args.model != "original" and ctx.oof_tables is not None and ctx.full_graphtext_emb is not None:
            model.set_graphtext_embeddings(ctx.full_graphtext_emb)
        if args.model == "original":
            ids = torch.arange(num_nodes, device=device).view(-1, 1)
            return model(ctx.graph, ids, ctx.rel, ctx.norm), None, None
        h, enc = model.forward_eval(
            ctx.graph, ctx.rel, ctx.norm, ctx.ppr_full, compact_graph=getattr(ctx, "compact_graph", None)
        )
        return h, enc.get("gamma"), enc.get("beta")


# ---------------------------------------------------------------- train steps per stage
def train_step_stage1a(model, args, kg, ctx, it, device):
    if ctx.oof_tables is not None:
        k = (it - 1) % len(ctx.oof_tables)
        model.set_graphtext_embeddings(ctx.oof_tables[k])
    if getattr(model, "full_1vsall", False):
        seen_ids = getattr(kg, "_seen_node_ids", None)
        if seen_ids is None:
            seen_ids = np.where(kg.train_degree > 0)[0].astype(np.int64)
            kg._seen_node_ids = seen_ids
        bs = min(max(int(args.cl_batch_size), 1024), len(seen_ids))
        sampled = np.random.choice(seen_ids, size=bs, replace=False).astype(np.int64)
        node_ids = torch.from_numpy(sampled).to(device)
    else:
        node_ids = torch.from_numpy(fdata.sample_node_batch(kg.num_nodes, args.cl_batch_size)).to(device)
    loss, parts, _ = model.forward_stage1a(node_ids)
    return loss, parts


def train_step_graph(model, args, kg, adj_list, train_deg_t, ctx, it, device, stage):
    if args.model == "original":
        g, node_id, edge_type, node_norm, samples, labels = (
            myutils.generate_sampled_graph_and_labels(
                kg.train_data,
                args.graph_batch_size,
                args.graph_split_size,
                kg.num_rels,
                adj_list,
                train_deg_t,
                args.negative_sample,
                args.edge_sampler,
            )
        )
        edge_norm = myutils.node_norm_2_edge_norm(g, torch.from_numpy(node_norm).view(-1, 1))
        node_id = torch.from_numpy(node_id).view(-1, 1).long().to(device)
        embed = model(
            g.to(device), node_id, torch.from_numpy(edge_type).to(device), edge_norm.to(device)
        )
        samples = torch.from_numpy(samples).to(device)
        labels = torch.from_numpy(labels).to(device)
        loss = model.get_loss(g, embed, samples, labels)
        with torch.no_grad():
            pred = torch.nn.functional.binary_cross_entropy_with_logits(
                model.calculate_score(embed, samples), labels
            )
        return loss, {"total": loss.detach(), "dm": loss.detach(), "dm_pred": pred}

    need_dm = stage in ("stage2", "joint")
    use_oof = (
        ctx.oof_folds is not None
        and ctx.oof_tables is not None
        and not (stage == "stage2" and getattr(args, "stage2_graphtext_version", None) == "full")
    )
    if use_oof:
        k = (it - 1) % len(ctx.oof_folds)
        model.set_graphtext_embeddings(ctx.oof_tables[k])
        oof_fold = ctx.oof_folds[k]
        b = fdata.generate_oof_subgraph_batch(
            oof_fold,
            args.graph_batch_size,
            args.graph_split_size,
            kg.num_rels,
            args.negative_sample,
            args.mask_neg_ratio,
            need_dm=need_dm,
        )
        ppr_adj = oof_fold.ppr.adjacency() if model.use_ppr else None
    else:
        if getattr(args, "stage2_graphtext_version", None) == "full" and ctx.full_graphtext_emb is not None:
            model.set_graphtext_embeddings(ctx.full_graphtext_emb)
        b = fdata.generate_subgraph_batch(
            kg.train_data,
            args.graph_batch_size,
            args.graph_split_size,
            kg.num_rels,
            adj_list,
            train_deg_t,
            args.negative_sample,
            args.edge_sampler,
            args.mask_neg_ratio,
            need_dm=need_dm,
        )
        ppr_adj = ctx.ppr.adjacency(b.masked_global_pairs) if model.use_ppr else None

    uniq_v = torch.from_numpy(b.uniq_v).to(device)
    edge_norm = myutils.node_norm_2_edge_norm(
        b.g_sub, torch.from_numpy(b.node_norm).view(-1, 1)
    )
    h, enc = model.forward_train(
        b.g_sub.to(device),
        uniq_v,
        torch.from_numpy(b.edge_type).to(device),
        edge_norm.to(device),
        ppr_adj,
    )
    batch = {
        "uniq_v": uniq_v,
        "dm_samples": torch.from_numpy(b.dm_samples).to(device),
        "dm_labels": torch.from_numpy(b.dm_labels).to(device),
        "mask_pairs": torch.from_numpy(b.mask_pairs).to(device),
        "mask_labels": torch.from_numpy(b.mask_labels).to(device),
    }
    return model.get_loss(h, enc, batch, stage=stage)


# ---------------------------------------------------------------- stage runners
def run_stage1a(model, args, kg, ctx, device, run_dir, log):
    ckpt_path = os.path.join(run_dir, "checkpoint_stage1a.pt")
    if getattr(model, "full_1vsall", False):
        n_iters = min(stage_iterations(args, "stage1a"), 500)
        optimizer = torch.optim.AdamW(model.projector_parameters(), lr=args.lr, weight_decay=1e-4)
        log(
            f"--- [STAGE 1A: View Alignment Pre-training (L_CL)] iterations={n_iters} "
            f"cl_batch_size=1024 lr={args.lr} ---"
        )
        window = []
        for it in range(1, n_iters + 1):
            model.train()
            loss, parts = train_step_stage1a(model, args, kg, ctx, it, device)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.projector_parameters(), args.grad_norm)
            optimizer.step()
            window.append(float(parts["cl"]))
            if it % args.log_every == 0 or it == n_iters:
                mean_cl = float(np.mean(window[-args.log_every :]))
                log(f"[stage1a] it {it}/{n_iters} | cl={mean_cl:.4f}")
        state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
        best = {"loss": float(window[-1]), "iteration": n_iters, "state": state}
        if bool(getattr(args, "save_checkpoints", 1)):
            torch.save(
                {
                    "stage": "stage1a",
                    "state_dict": state,
                    "iteration": n_iters,
                    "valid_cl_loss": float(window[-1]),
                    "args": vars(args),
                },
                ckpt_path,
            )
        log(f"[stage1a done] iteration={n_iters} L_CL={best['loss']:.4f} -> {ckpt_path}")
        return ckpt_path, best

    n_iters = stage_iterations(args, "stage1a")
    eval_every = min(args.evaluate_every_stage1a, n_iters)
    optimizer = model.build_optimizer("stage1a", lr=args.lr)
    log(
        f"--- [STAGE 1A: View Alignment Pre-training (L_CL)] iterations={n_iters} "
        f"cl_batch_size={args.cl_batch_size} lr={args.lr} ---"
    )
    best = {"loss": float("inf"), "iteration": 0, "state": None}
    window = []

    for it in range(1, n_iters + 1):
        model.train()
        loss, parts = train_step_stage1a(model, args, kg, ctx, it, device)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.projector_parameters(), args.grad_norm)
        optimizer.step()
        window.append({k: float(v) for k, v in parts.items()})
        if not math.isfinite(float(loss)):
            raise FloatingPointError(f"Stage 1A loss is {float(loss)} at iteration {it}")

        if it % args.log_every == 0 or it == n_iters:
            mean_cl = float(np.mean([w["cl"] for w in window[-args.log_every :]]))
            log(f"[stage1a] it {it}/{n_iters} | cl={mean_cl:.4f}")

        if it % eval_every == 0 or it == n_iters:
            if ctx.oof_tables is not None and ctx.full_graphtext_emb is not None:
                model.set_graphtext_embeddings(ctx.full_graphtext_emb)
            val_cl = fevaluate.valid_cl_loss(model, kg.valid_nodes, args.cl_batch_size, device)
            mean_train_cl = float(np.mean([w["cl"] for w in window]))
            log(
                f"[stage1a valid] it {it} | train L_CL={mean_train_cl:.4f} | valid L_CL={val_cl:.4f}"
            )
            window = []
            if val_cl < best["loss"]:
                best = {
                    "loss": val_cl,
                    "iteration": it,
                    "state": copy.deepcopy(
                        {k: v.detach().cpu() for k, v in model.state_dict().items()}
                    ),
                }
                torch.save(
                    {
                        "stage": "stage1a",
                        "state_dict": best["state"],
                        "iteration": it,
                        "valid_cl_loss": val_cl,
                        "args": vars(args),
                    },
                    ckpt_path,
                )

    model.load_state_dict(best["state"])
    log(
        f"[stage1a done] best iteration={best['iteration']} valid L_CL={best['loss']:.4f} -> {ckpt_path}"
    )
    return ckpt_path, best


def run_stage1b(model, args, kg, adj_list, train_deg_t, ctx, device, run_dir, log):
    ckpt_path = os.path.join(run_dir, "checkpoint_stage1b.pt")
    save_ckpt = bool(getattr(args, "save_checkpoints", 1))
    if getattr(model, "full_1vsall", False) and ctx.compact_graph is not None:
        if not bool(getattr(args, "run_stage1b_mask", 0)):
            log(
                "--- [STAGE 1B (Full-Graph Preserved Alignment)] Preserving Stage 1A view alignment & gamma=0.5 gate ---"
            )
            state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
            best = {"loss": 0.0, "iteration": 0, "state": state}
            if save_ckpt:
                torch.save(
                    {
                        "stage": "stage1b",
                        "state_dict": state,
                        "iteration": 0,
                        "valid_mask_loss": 0.0,
                        "args": vars(args),
                    },
                    ckpt_path,
                )
            log(f"[stage1b done] preserved Stage 1A state -> {ckpt_path}")
            return ckpt_path, best

        # Full-Graph Masked Graph Modeling (L_mask) on CompactRelationGraph
        n_iters = min(stage_iterations(args, "stage1b"), 150)
        optimizer = model.build_optimizer(
            "stage1b", lr=args.lr, lr_proj_stage1b=args.lr_proj_stage1b
        )
        drop_edge = float(getattr(args, "drop_edge_1vsall", 0.15))
        train_triples_gpu = torch.from_numpy(kg.train_data).long().to(device)
        num_train = len(train_triples_gpu)
        bs_mask = min(2048, num_train)
        log(
            f"--- [STAGE 1B (Full-Graph Masked Graph Modeling L_mask)] iterations={n_iters} "
            f"batch_size={bs_mask} lr={args.lr} lr_proj={args.lr_proj_stage1b} ---"
        )
        window = []
        for it in range(1, n_iters + 1):
            model.train()
            if ctx.oof_tables is not None:
                k = (it - 1) % len(ctx.oof_tables)
                model.set_graphtext_embeddings(ctx.oof_tables[k])
            idx = torch.randint(0, num_train, (bs_mask,), device=device)
            pos = train_triples_gpu[idx]
            neg_pairs = torch.randint(0, kg.num_nodes, (bs_mask, 2), device=device)
            mask_pairs = torch.cat([pos[:, [0, 2]], neg_pairs], dim=0)
            mask_labels = torch.cat(
                [pos[:, 1], torch.full((bs_mask,), kg.num_rels, dtype=torch.long, device=device)],
                dim=0,
            )
            h_all, _, _ = model.forward_full_1vsall(
                ctx.compact_graph, ppr_adj=ctx.ppr_full, drop_edge=drop_edge
            )
            loss = model.mask_loss(h_all, mask_pairs, mask_labels)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_norm)
            optimizer.step()
            window.append(float(loss.detach()))
            if it % max(args.log_every // 2, 1) == 0 or it == n_iters:
                log(f"[stage1b] it {it}/{n_iters} | mask={float(np.mean(window[-50:])):.4f}")
        state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
        best = {"loss": float(window[-1]), "iteration": n_iters, "state": state}
        if save_ckpt:
            torch.save(
                {
                    "stage": "stage1b",
                    "state_dict": state,
                    "iteration": n_iters,
                    "valid_mask_loss": best["loss"],
                    "args": vars(args),
                },
                ckpt_path,
            )
        log(f"[stage1b done] iteration={n_iters} L_mask={best['loss']:.4f} -> {ckpt_path}")
        return ckpt_path, best

    n_iters = stage_iterations(args, "stage1b")
    eval_every = min(args.evaluate_every_stage1b, n_iters)
    optimizer = model.build_optimizer(
        "stage1b", lr=args.lr, lr_proj_stage1b=args.lr_proj_stage1b
    )
    log(
        f"--- [STAGE 1B: Masked Graph Modeling (L_mask)] iterations={n_iters} "
        f"lr={args.lr} lr_proj={args.lr_proj_stage1b} ---"
    )
    best = {"loss": float("inf"), "iteration": 0, "state": None}
    window = []

    for it in range(1, n_iters + 1):
        model.train()
        loss, parts = train_step_graph(
            model, args, kg, adj_list, train_deg_t, ctx, it, device, stage="stage1b"
        )
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_norm)
        optimizer.step()
        window.append({k: float(v) for k, v in parts.items()})
        if not math.isfinite(float(loss)):
            raise FloatingPointError(f"Stage 1B loss is {float(loss)} at iteration {it}")

        if it % args.log_every == 0 or it == n_iters:
            mean_mask = float(np.mean([w["mask"] for w in window[-args.log_every :]]))
            log(f"[stage1b] it {it}/{n_iters} | mask={mean_mask:.4f}")

        if it % eval_every == 0 or it == n_iters:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            emb, gamma, beta = embed_all(model, args, ctx, device, kg.num_nodes)
            val_mask = fevaluate.valid_mask_loss(
                model, emb, kg.valid_data, kg.num_rels, args.mask_neg_ratio, seed=args.seed
            )
            g_stats = fevaluate.gamma_by_degree(gamma, kg.train_degree) if gamma is not None else {}
            if beta is not None:
                g_stats.update(fevaluate.beta_by_degree(beta, kg.train_degree))
            mean_train_mask = float(np.mean([w["mask"] for w in window]))
            log(
                f"[stage1b valid] it {it} | train L_mask={mean_train_mask:.4f} | "
                f"valid L_mask={val_mask:.4f} | "
                + " ".join(f"{k}={v:.3f}" for k, v in g_stats.items() if k != "gamma_deg_3to10")
            )
            window = []
            if val_mask < best["loss"]:
                best = {
                    "loss": val_mask,
                    "iteration": it,
                    "state": copy.deepcopy(
                        {k: v.detach().cpu() for k, v in model.state_dict().items()}
                    ),
                }
                torch.save(
                    {
                        "stage": "stage1b",
                        "state_dict": best["state"],
                        "iteration": it,
                        "valid_mask_loss": val_mask,
                        "args": vars(args),
                    },
                    ckpt_path,
                )
            del emb, gamma, beta
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    model.load_state_dict(best["state"])
    log(
        f"[stage1b done] best iteration={best['iteration']} valid L_mask={best['loss']:.4f} -> {ckpt_path}"
    )
    return ckpt_path, best


def run_stage2_or_joint(model, args, kg, adj_list, train_deg_t, ctx, device, run_dir, log, stage):
    ckpt_path = os.path.join(run_dir, "best.pt")
    save_ckpt = bool(getattr(args, "save_checkpoints", 1))
    if stage in ("stage2", "joint") and getattr(model, "full_1vsall", False) and ctx.compact_graph is not None:
        if stage == "stage2":
            model.remove_auxiliary_heads()
        for p in model.projector_parameters():
            p.requires_grad_(True)
        if ctx.full_graphtext_emb is not None:
            model.set_graphtext_embeddings(ctx.full_graphtext_emb)

        n_epochs = int(getattr(args, "epochs_1vsall", 12))
        batch_size = int(getattr(args, "batch_size_1vsall", 4096))
        lr_2 = float(getattr(args, "lr_1vsall", 0.002))
        wd_2 = float(getattr(args, "wd_1vsall", 1e-4))
        drop_edge = float(getattr(args, "drop_edge_1vsall", 0.15))
        w_cl = float(getattr(args, "lambda_cl", 1.0))
        w_mask = float(getattr(args, "lambda_mask", 1.0))

        train_triples_gpu = torch.from_numpy(kg.train_data).long().to(device)
        num_train = len(train_triples_gpu)
        max_steps_ep = int(getattr(args, "max_steps_per_epoch_1vsall", 0))
        steps_per_epoch = (num_train + batch_size - 1) // batch_size
        if max_steps_ep > 0:
            steps_per_epoch = min(steps_per_epoch, max_steps_ep)
        total_steps = n_epochs * steps_per_epoch

        trainable_params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(trainable_params, lr=lr_2, weight_decay=wd_2)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=total_steps, eta_min=1e-4
        )
        log(
            f"--- [{stage.upper()} (Full-Graph 1-vs-All + Bilateral Cold-Start)] epochs={n_epochs} "
            f"steps={total_steps} batch_size={batch_size} lr={lr_2} drop_edge={drop_edge} ---"
        )
        best = {"mrr": -1.0, "iteration": 0, "state": None}
        global_it = 0

        for epoch in range(1, n_epochs + 1):
            model.train()
            perm = torch.randperm(num_train, device=device)
            ep_losses = []
            for step in range(steps_per_epoch):
                global_it += 1
                idx = perm[step * batch_size : (step + 1) * batch_size]
                b = train_triples_gpu[idx]
                h_all, h_cold, enc = model.forward_full_1vsall(
                    ctx.compact_graph, ppr_adj=ctx.ppr_full, drop_edge=drop_edge
                )
                loss, parts = model.loss_full_1vsall(h_all, h_cold, b)
                if stage == "joint":
                    uniq_b = torch.unique(torch.cat([b[:, 0], b[:, 2]]))
                    if len(uniq_b) > 1024:
                        uniq_b = uniq_b[torch.randperm(len(uniq_b), device=device)[:1024]]
                    loss_cl = model.cl_loss(
                        {"g_unit": enc["g_unit"][uniq_b], "t_unit": enc["t_unit"][uniq_b]}
                    )
                    n_m = min(len(b), 2048)
                    neg_p = torch.randint(0, kg.num_nodes, (n_m, 2), device=device)
                    m_pairs = torch.cat([b[:n_m, [0, 2]], neg_p], dim=0)
                    m_labels = torch.cat(
                        [b[:n_m, 1], torch.full((n_m,), kg.num_rels, dtype=torch.long, device=device)],
                        dim=0,
                    )
                    loss_mask = model.mask_loss(h_all, m_pairs, m_labels)
                    loss = loss + w_cl * loss_cl + w_mask * loss_mask
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable_params, args.grad_norm)
                optimizer.step()
                scheduler.step()
                ep_losses.append(float(loss.detach()))

            mean_loss = float(np.mean(ep_losses))
            log(f"[{stage}] epoch {epoch:02d}/{n_epochs} (it {global_it}) | loss={mean_loss:.4f}")

            if epoch % 3 == 0 or epoch == n_epochs:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                emb, gamma, beta = embed_all(model, args, ctx, device, kg.num_nodes)
                val_eval_data = kg.valid_data
                if len(val_eval_data) > 25_000:
                    val_rng = getattr(kg, "_val_sub_idx", None)
                    if val_rng is None:
                        val_rng = np.random.RandomState(42).choice(len(val_eval_data), 25_000, replace=False)
                        kg._val_sub_idx = val_rng
                    val_eval_data = val_eval_data[val_rng]
                rows = fevaluate.evaluate(
                    emb,
                    model.relation_weights,
                    val_eval_data,
                    kg.total_data,
                    kg.train_degree,
                    protocols=("full",),
                    batch_size=max(int(args.eval_batch_size), 512),
                    known=ctx.known,
                )
                valid_mrr = next(r["MRR"] for r in rows if r["slice"] == "c4_overall")
                valid_c2 = next(r["MRR"] for r in rows if r["slice"] == "c2_one_seen")
                valid_mr = next(r["MR"] for r in rows if r["slice"] == "c4_overall")
                g_stats = (
                    fevaluate.gamma_by_degree(gamma, kg.train_degree) if gamma is not None else {}
                )
                if beta is not None:
                    g_stats.update(fevaluate.beta_by_degree(beta, kg.train_degree))
                log(
                    f"[valid] epoch {epoch:02d} (it {global_it}) | loss={mean_loss:.4f} | "
                    f"valid MRR(full)={valid_mrr:.4f} | valid c2_MRR={valid_c2:.4f} | valid MR={valid_mr:.1f} | "
                    + " ".join(
                        f"{k}={v:.3f}" for k, v in g_stats.items() if k != "gamma_deg_3to10"
                    )
                )
                if valid_mrr > best["mrr"]:
                    best = {
                        "mrr": valid_mrr,
                        "iteration": global_it,
                        "state": copy.deepcopy(
                            {k: v.detach().cpu() for k, v in model.state_dict().items()}
                        ),
                    }
                    if save_ckpt:
                        torch.save(
                            {
                                "stage": stage,
                                "state_dict": best["state"],
                                "iteration": global_it,
                                "valid_mrr": valid_mrr,
                                "args": vars(args),
                            },
                            ckpt_path,
                        )
                del emb, gamma, beta
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        model.load_state_dict(best["state"])
        return best, total_steps

    n_iters = stage_iterations(args, stage)
    eval_every = min(args.evaluate_every, n_iters)
    if args.model == "original":
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    else:
        optimizer = model.build_optimizer(
            stage, lr=args.lr, lr_proj_stage1b=args.lr_proj_stage1b, lr_proj_stage2=args.lr_proj_stage2
        )
    log(
        f"--- [{stage.upper()}: Target Task Fine-tuning] iterations={n_iters} "
        f"lr={args.lr} lr_proj={args.lr_proj_stage2 if stage == 'stage2' else args.lr} ---"
    )
    best = {"mrr": -1.0, "iteration": 0, "state": None}
    window = []

    for it in range(1, n_iters + 1):
        model.train()
        loss, parts = train_step_graph(
            model, args, kg, adj_list, train_deg_t, ctx, it, device, stage=stage
        )
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_norm)
        optimizer.step()
        window.append({k: float(v) for k, v in parts.items()})
        if not math.isfinite(float(loss)):
            raise FloatingPointError(f"{stage} loss is {float(loss)} at iteration {it}")

        if it % args.log_every == 0 or it == n_iters:
            mean = {k: np.mean([w[k] for w in window[-args.log_every :]]) for k in window[-1]}
            log(f"[{stage}] it {it}/{n_iters} | " + " ".join(f"{k}={v:.4f}" for k, v in sorted(mean.items())))

        if it % eval_every == 0 or it == n_iters:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            emb, gamma, beta = embed_all(model, args, ctx, device, kg.num_nodes)
            rows = fevaluate.evaluate(
                emb,
                model.relation_weights,
                kg.valid_data,
                kg.total_data,
                kg.train_degree,
                protocols=("full",),
                known=ctx.known,
            )
            valid_mrr = next(r["MRR"] for r in rows if r["slice"] == "c4_overall")
            g_stats = fevaluate.gamma_by_degree(gamma, kg.train_degree) if gamma is not None else {}
            if beta is not None:
                g_stats.update(fevaluate.beta_by_degree(beta, kg.train_degree))
            mean_dm = float(np.mean([w["dm"] for w in window]))
            log(
                f"[valid] it {it} | train L_DM(mean since last eval)={mean_dm:.4f} | "
                f"valid MRR(full)={valid_mrr:.4f} | "
                + " ".join(f"{k}={v:.3f}" for k, v in g_stats.items() if k != "gamma_deg_3to10")
            )
            window = []
            if valid_mrr > best["mrr"]:
                best = {
                    "mrr": valid_mrr,
                    "iteration": it,
                    "state": copy.deepcopy(
                        {k: v.detach().cpu() for k, v in model.state_dict().items()}
                    ),
                }
                torch.save(
                    {
                        "stage": stage,
                        "state_dict": best["state"],
                        "iteration": it,
                        "valid_mrr": valid_mrr,
                        "args": vars(args),
                    },
                    ckpt_path,
                )
            del emb, gamma, beta
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    model.load_state_dict(best["state"])
    return best, n_iters


# ---------------------------------------------------------------- main
def main(args):
    args = apply_config(args)
    t_start = time.time()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and args.gpu >= 0 else "cpu")

    run_dir = args.run_dir or os.path.join(
        DEFAULT_RUNS_DIR,
        os.path.basename(os.path.normpath(args.data)),
        f"{args.config}_{args.encoder}{'_' + args.embedding_tag if args.embedding_tag else ''}",
        f"seed{args.seed}{args.run_suffix}",
    )
    os.makedirs(run_dir, exist_ok=True)
    log = Tee(os.path.join(run_dir, "train.log"))
    try:
        log("args:", json.dumps({k: v for k, v in vars(args).items() if k != "stages"}, sort_keys=True))
        log("stages:", list(args.stages))

        kg = fdata.load_kg(args.data)
        is_oof = args.graphtext_version == "oof"
        eval_gt_version = "full" if is_oof else args.graphtext_version

        gt_dim = None if (args.model == "original" and args.graphtext_embedding_file) else fdata.EMBEDDING_DIM
        graphtext_emb, graphtext_file = fdata.load_graphtext_embedding(
            kg.data_dir,
            kg.num_nodes,
            args.encoder,
            eval_gt_version,
            args.graphtext_embedding_file,
            args.embedding_tag,
            dim=gt_dim,
        )
        name_emb, name_file = fdata.load_name_embedding(
            kg.data_dir, kg.num_nodes, args.encoder, args.name_embedding_file, args.embedding_tag
        )

        need_compact = args.model != "original" and bool(getattr(args, "full_1vsall", 0))
        oof_folds, oof_tables = None, None
        if is_oof:
            oof_tables, oof_fnames = fdata.load_all_fold_graphtext_embeddings(
                kg.data_dir, kg.num_nodes, args.encoder, args.embedding_tag
            )
            if not need_compact:
                oof_folds = fdata.build_oof_folds(kg, device=device)
            graphtext_file = f"oof({','.join(oof_fnames.values())})->eval:{graphtext_file}"

        log(
            f"data {kg.name}: N={kg.num_nodes} R={kg.num_rels} train/valid/test="
            f"{len(kg.train_data)}/{len(kg.valid_data)}/{len(kg.test_data)} | "
            f"graphtext={graphtext_file} name={name_file} | device={device}"
        )

        model = build_model(args, kg, graphtext_emb, name_emb).to(device)
        log(
            f"config {args.config} (model={args.model}, d={args.n_hidden}, proj_inter={args.projector_hidden}) "
            f"params={sum(p.numel() for p in model.parameters() if p.requires_grad)}"
        )

        need_ppr = args.model != "original" and bool(args.use_ppr)
        ctx = EvalContext(
            kg,
            device,
            need_ppr,
            full_graphtext_emb=graphtext_emb,
            oof_folds=oof_folds,
            oof_tables=oof_tables,
            need_compact=need_compact,
            rel_balance_alpha=float(getattr(args, "rel_balance_alpha", 0.5)),
        )
        adj_list = None if need_compact else myutils.get_adj(kg.num_nodes, kg.train_data)
        train_deg_t = torch.from_numpy(kg.train_degree).float().view(-1, 1)

        # Load external stage1a/stage1b checkpoints if provided via CLI
        if args.stage1a_checkpoint:
            log(f"Loading Stage 1A checkpoint from {args.stage1a_checkpoint}")
            model.load_stage1a_checkpoint(args.stage1a_checkpoint, map_location=device)
        if args.stage1b_checkpoint:
            log(f"Loading Stage 1B checkpoint from {args.stage1b_checkpoint}")
            model.load_stage1b_checkpoint(args.stage1b_checkpoint, map_location=device)

        # Execute stages in sequence
        for st in args.stages:
            if st == "stage1a":
                ckpt_1a, _ = run_stage1a(model, args, kg, ctx, device, run_dir, log)
                if len(args.stages) == 1:
                    return {"stage": "stage1a", "checkpoint": ckpt_1a}
            elif st == "stage1b":
                ckpt_1b, _ = run_stage1b(
                    model, args, kg, adj_list, train_deg_t, ctx, device, run_dir, log
                )
                if len(args.stages) == 1:
                    return {"stage": "stage1b", "checkpoint": ckpt_1b}
            elif st in ("stage2", "joint"):
                best, n_iters = run_stage2_or_joint(
                    model, args, kg, adj_list, train_deg_t, ctx, device, run_dir, log, stage=st
                )
            else:
                raise ValueError(f"Unsupported stage {st!r}")

        # ------------------------------------------------ Final test evaluation on best Stage 2 / Joint checkpoint
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        emb, gamma, beta = embed_all(model, args, ctx, device, kg.num_nodes)
        w = model.relation_weights
        eval_protocols = tuple(
            p.strip() for p in getattr(args, "protocols", "sampled,full").split(",") if p.strip()
        )
        test_eval_data = kg.test_data
        max_test_eval = int(getattr(args, "max_test_eval", 0))
        if max_test_eval > 0 and len(test_eval_data) > max_test_eval:
            test_sub_idx = np.random.RandomState(42).choice(
                len(test_eval_data), max_test_eval, replace=False
            )
            test_eval_data = test_eval_data[test_sub_idx]
        rows = fevaluate.evaluate(
            emb,
            w,
            test_eval_data,
            kg.total_data,
            kg.train_degree,
            protocols=eval_protocols,
            neg_sample_size_eval=args.neg_sample_size_eval,
            seed=args.seed,
            batch_size=args.eval_batch_size,
            known=ctx.known,
        )
        diag = fevaluate.gamma_by_degree(gamma, kg.train_degree) if gamma is not None else {}
        if beta is not None:
            diag.update(fevaluate.beta_by_degree(beta, kg.train_degree))
        diag["dm_train_eval"] = fevaluate.dm_loss_same_way(
            emb, w, kg.train_data, kg.num_nodes, args.negative_sample, seed=args.seed
        )
        diag["dm_valid_eval"] = fevaluate.dm_loss_same_way(
            emb, w, kg.valid_data, kg.num_nodes, args.negative_sample, seed=args.seed
        )
        elapsed = round(time.time() - t_start, 1)

        common = {
            "dataset": kg.name,
            "config": f"{args.config}{args.run_suffix}",
            "encoder": args.encoder,
            "graphtext_file": graphtext_file,
            "name_file": name_file,
            "seed": args.seed,
            "best_iteration": best["iteration"],
            "elapsed_time": elapsed,
            "runtime_sec": elapsed,
            "valid_MRR_best": best["mrr"],
            "iterations": n_iters,
            "run_dir": run_dir,
            **diag,
        }
        out_rows = [{**common, **r} for r in rows]
        write_results(args.results_csv, out_rows)
        with open(os.path.join(run_dir, "test_results.json"), "w") as f:
            json.dump(out_rows, f, indent=1)
        for r in out_rows:
            log(
                f"[test] {r['protocol']:7s} {r['slice']:15s} n={r['n_edges']:6d} MRR={r['MRR']:.4f} "
                f"H@1={r['H@1']:.4f} H@3={r['H@3']:.4f} H@10={r['H@10']:.4f} MR={r['MR']:.1f}"
            )
        log(
            f"best iteration {best['iteration']} valid MRR {best['mrr']:.4f} | diag "
            + json.dumps({k: round(v, 4) for k, v in diag.items() if not math.isnan(v)})
            + f" | elapsed_time {elapsed:.1f}s"
        )
        return out_rows
    finally:
        log.close()


def write_results(path, rows):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "a+", newline="") as f:
        fcntl.flock(f.fileno(), fcntl.LOCK_EX)
        try:
            f.seek(0, os.SEEK_END)
            new = f.tell() == 0
            w = csv.DictWriter(f, fieldnames=RESULT_FIELDS, extrasaction="ignore")
            if new:
                w.writeheader()
            for r in rows:
                w.writerow(r)
            f.flush()
        finally:
            fcntl.flock(f.fileno(), fcntl.LOCK_UN)


def build_parser():
    p = argparse.ArgumentParser(
        description="FuseLinker+ 3-Stage Hierarchical Training",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--data", default="kegg50k")
    p.add_argument(
        "--config",
        default="full-3stage",
        choices=ABLATION_ORDER + ["custom"],
        help="ablation preset; 'custom' uses the individual flags below",
    )
    p.add_argument(
        "--stage",
        default="auto",
        choices=["auto", "stage1a", "stage1b", "stage2", "joint"],
        help="training stage ('auto' runs the full sequence defined by --config)",
    )
    p.add_argument("--stage1a_checkpoint", default=None, help="path to checkpoint_stage1a.pt")
    p.add_argument("--stage1b_checkpoint", default=None, help="path to checkpoint_stage1b.pt")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--gpu", type=int, default=0, help="-1 = CPU")
    # inputs
    p.add_argument("--encoder", default="pubmedbert", choices=fdata.ENCODERS)
    p.add_argument(
        "--embedding_tag",
        default="rich",
        help="file-name tag: 'rich' -> fp_name_rich_<enc>_768.npy",
    )
    p.add_argument(
        "--graphtext_version",
        default="full",
        choices=["full", "fold0", "fold1", "fold2", "oof"],
        help="full | fold0 | fold1 | fold2 | oof (3-fold dynamic switching during training)",
    )
    p.add_argument(
        "--stage2_graphtext_version",
        default=None,
        choices=[None, "full", "oof"],
        help="override graphtext version for Stage 2 (e.g. 'full' in alt-gate_hybrid)",
    )
    p.add_argument("--graphtext_embedding_file", default=None)
    p.add_argument("--name_embedding_file", default=None)
    p.add_argument("--input_norm", default="minmax", choices=["minmax", "zscore", "none"])
    p.add_argument("--freeze", action="store_true", help="freeze the two input tables")
    p.add_argument("--no_freeze", action="store_true", help="explicitly keep input tables unfrozen")
    # architecture (384d hidden space & Funnel Projector 768->512->384)
    p.add_argument("--model", default="plus", choices=["plus", "original"])
    p.add_argument("--n_hidden", type=int, default=384)
    p.add_argument("--projector_hidden", type=int, default=512)
    p.add_argument("--input_fusion", default="gate", choices=["fixed", "gate"])
    p.add_argument("--w", type=float, default=0.5, help="fixed fusion: (1-w)*graphtext + w*name")
    p.add_argument(
        "--fusion_scale",
        type=int,
        default=1,
        help="multiply z_v by sqrt(d) so unit-norm views have unit per-dim variance (1=on, 0=off)",
    )
    p.add_argument("--use_ppr", type=int, default=1)
    p.add_argument("--ppr_alpha", type=float, default=0.15)
    p.add_argument("--ppr_k", type=int, default=10)
    p.add_argument("--branch_mode", default="parallel", choices=["parallel", "serial", "ppr_only"])
    p.add_argument("--branch_fusion", default="mlp", choices=["mlp", "gate"])
    p.add_argument("--residual", type=int, default=1, help="add z_sub to the fused output")
    p.add_argument("--mask_head", default="relation", choices=["relation", "link"])
    p.add_argument("--mask_neg_ratio", type=float, default=1.0)
    p.add_argument("--lambda_cl", type=float, default=1.0)
    p.add_argument("--lambda_mask", type=float, default=1.0)
    p.add_argument("--cl_temperature", type=float, default=0.1)
    p.add_argument("--cl_batch_size", type=int, default=512, help="node batch size in Stage 1A")
    # R-GCN & optimization hyper-parameters
    p.add_argument("--num_bases", type=int, default=24, help="divisor of 384 for RelGraphConv bdd")
    p.add_argument("--num_hidden_layers", type=int, default=1)
    p.add_argument("--dropout", type=float, default=0.2, help="R-GCN dropout")
    p.add_argument("--dropout_input", type=float, default=0.2, help="FunnelProjector dropout")
    p.add_argument("--use_self_loop", type=int, default=1)
    p.add_argument("--reg_param", type=float, default=0.01)
    p.add_argument("--lr", type=float, default=0.001)
    p.add_argument("--lr_proj_stage1b", type=float, default=0.0001)
    p.add_argument("--lr_proj_stage2", type=float, default=0.0003)
    p.add_argument("--grad_norm", type=float, default=1.0)
    p.add_argument("--graph_batch_size", type=int, default=250)
    p.add_argument("--graph_split_size", type=float, default=0.5)
    p.add_argument("--negative_sample", type=int, default=20)
    p.add_argument("--edge_sampler", default="uniform", choices=["uniform", "neighbor"])
    # stage iterations & evaluation intervals
    p.add_argument(
        "--iterations",
        type=int,
        default=None,
        help="explicit iteration count for single-stage runs (or Stage 2 override)",
    )
    p.add_argument("--iterations_stage1a", type=int, default=800)
    p.add_argument("--iterations_stage1b", type=int, default=1200)
    p.add_argument("--iterations_stage2", type=int, default=4000)
    p.add_argument("--evaluate_every_stage1a", type=int, default=200)
    p.add_argument("--evaluate_every_stage1b", type=int, default=300)
    p.add_argument("--evaluate_every", type=int, default=500)
    p.add_argument("--log_every", type=int, default=100)
    p.add_argument("--neg_sample_size_eval", type=int, default=100)
    p.add_argument("--eval_batch_size", type=int, default=256)
    p.add_argument("--max_test_eval", type=int, default=0, help="cap test triples evaluated if >0 (0=all)")
    p.add_argument("--protocols", default="sampled,full", help="comma-separated evaluation protocols")
    # Full-Graph 1-vs-All + Bilateral Cold-Start Inductive hyper-parameters
    p.add_argument("--full_1vsall", type=int, default=0, help="enable Full-Graph 1-vs-All + Cold-Start Inductive training")
    p.add_argument("--rel_balance_alpha", type=float, default=0.5, help="blend ratio for per-relation degree norm")
    p.add_argument("--deg_conf_tau", type=float, default=0.0, help="smooth degree confidence tau for struct_emb")
    p.add_argument("--epochs_1vsall", type=int, default=12, help="number of Stage 2 epochs in full_1vsall mode")
    p.add_argument("--batch_size_1vsall", type=int, default=4096, help="batch size in full_1vsall Stage 2")
    p.add_argument("--max_steps_per_epoch_1vsall", type=int, default=0, help="cap steps per epoch in full_1vsall Stage 2 (0=all)")
    p.add_argument("--lr_1vsall", type=float, default=0.002, help="learning rate in full_1vsall Stage 2")
    p.add_argument("--wd_1vsall", type=float, default=1e-4, help="weight decay in full_1vsall Stage 2")
    p.add_argument("--drop_edge_1vsall", type=float, default=0.15, help="DropEdge probability in full_1vsall Stage 2")
    p.add_argument("--label_smoothing", type=float, default=0.05, help="label smoothing for 1-vs-All CE")
    p.add_argument("--lambda_cold", type=float, default=0.35, help="weight for bilateral cold-start inductive loss")
    p.add_argument("--lambda_align_cold", type=float, default=0.5, help="weight for cold-to-full alignment loss")
    p.add_argument("--use_struct_emb", type=int, default=1, help="enable degree-masked struct_emb residual")
    p.add_argument("--use_deg_gate", type=int, default=1, help="force gamma_eff=0 on degree-0 nodes")
    p.add_argument("--run_stage1b_mask", type=int, default=0, help="run full-graph L_mask in Stage 1B when full_1vsall=1")
    p.add_argument("--save_checkpoints", type=int, default=1, help="save .pt checkpoints to disk (1=on, 0=off)")
    # outputs (never inside a dataset directory)
    p.add_argument("--results_csv", default=str(DEFAULT_RESULTS_CSV))
    p.add_argument("--run_dir", default=None)
    p.add_argument("--run_suffix", default="")
    return p


if __name__ == "__main__":
    main(build_parser().parse_args())
