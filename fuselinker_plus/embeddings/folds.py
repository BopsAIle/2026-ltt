"""Step 7: out-of-fold split of the TRAIN edges.

Every unordered node pair of train (with all its triples) goes to one fold 0..k-1 (seed 42, balanced by
pair count). Version `fold{k}` of the graph-text / features is built from train MINUS fold k, so in stage 2
E_mask = (part of) fold k and E_obs = the other folds see exactly the edges the text was built from.
"""
from __future__ import annotations

import random
from pathlib import Path

N_FOLDS = 3
SEED = 42


def assign_folds(train, k: int = N_FOLDS, seed: int = SEED) -> list[int]:
    pairs = sorted({tuple(sorted((h, t))) for h, _, t in train})
    random.Random(seed).shuffle(pairs)
    fold_of = {p: i % k for i, p in enumerate(pairs)}
    return [fold_of[tuple(sorted((h, t)))] for h, _, t in train]


def without_fold(train, folds, k: int):
    return [tr for tr, f in zip(train, folds) if f != k]


def versions(train, folds, k: int = N_FOLDS) -> dict[str, list]:
    out = {"full": list(train)}
    for i in range(k):
        out[f"fold{i}"] = without_fold(train, folds, i)
    return out


def write_folds(path: Path, train, folds) -> None:
    with open(path, "w") as f:
        f.write("head\trelation\ttail\tfold\n")
        for (h, r, t), k in zip(train, folds):
            f.write(f"{h}\t{r}\t{t}\t{k}\n")


def read_folds(path: Path) -> list[int]:
    with open(path) as f:
        next(f)
        return [int(line.rstrip("\n").split("\t")[3]) for line in f]
