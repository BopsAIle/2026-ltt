"""Section 13.5 Proposed Best Model Entrypoint: FuseLinker+ Hybrid (alt-gate_hybrid).

This module provides:
1. `get_best_config(dataset)`: Return the optimal hyperparameters for the proposed model.
2. CLI entrypoint: `python -m fuselinker_plus.best --data kegg50k`
   Runs the full 3-Stage Hybrid training (Stage 1A OOF -> Stage 1B OOF -> Stage 2 Full)
   with the tuned iteration counts from Section 13.5.
"""
from __future__ import annotations

import argparse
import sys

from fuselinker_plus.train import (
    BEST_DATASET_CONFIGS,
    build_parser,
    main as train_main,
)


def get_best_config(dataset: str) -> dict:
    """Return the tuned hyperparameters for the optimal FuseLinker+ Hybrid model."""
    base_config = {
        "config": "best",
        "model": "plus",
        "input_fusion": "gate",
        "fusion_scale": 1,
        "n_hidden": 384,
        "projector_hidden": 512,
        "use_ppr": 1,
        "branch_mode": "parallel",
        "branch_fusion": "gate",
        "residual": 1,
        "graphtext_version": "oof",
        "stage2_graphtext_version": "full",
        "stages": ("stage1a", "stage1b", "stage2"),
    }
    dset_overrides = BEST_DATASET_CONFIGS.get(dataset, {})
    base_config.update(dset_overrides)
    return base_config


def build_best_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Run the Proposed Best Model from Section 13.5: FuseLinker+ Hybrid",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--data",
        default="kegg50k",
        choices=["kegg50k", "suppkg_v1", "hetionet_aligned", "primekg"],
        help="Target dataset",
    )
    p.add_argument(
        "--encoder",
        default="pubmedbert",
        choices=["pubmedbert", "bert", "flant5"],
        help="Text embedding LLM backbone",
    )
    p.add_argument("--seed", type=int, default=42, help="Random seed")
    p.add_argument("--gpu", type=int, default=0, help="GPU index (-1 for CPU)")
    p.add_argument(
        "--dry_run",
        action="store_true",
        help="Print resolved configuration and exit without training",
    )
    return p


def main(argv=None):
    if argv is None:
        argv = sys.argv[1:]

    # Parse primary arguments first
    best_parser = build_best_parser()
    known_args, remaining_argv = best_parser.parse_known_args(argv)

    cfg = get_best_config(known_args.data)
    if known_args.dry_run:
        print(f"=== Optimal Configuration for {known_args.data} (Section 13.5) ===")
        for k, v in cfg.items():
            print(f"  {k}: {v}")
        return

    # Forward to train.py with default optimal parameters
    train_args_list = [
        "--data", known_args.data,
        "--config", "best",
        "--encoder", known_args.encoder,
        "--seed", str(known_args.seed),
        "--gpu", str(known_args.gpu),
    ] + remaining_argv

    full_parser = build_parser()
    parsed_train_args = full_parser.parse_args(train_args_list)
    train_main(parsed_train_args)


if __name__ == "__main__":
    main()
