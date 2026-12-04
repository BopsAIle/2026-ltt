"""Shared helpers: paths, split reading, and the node order FuseLinker's `Data` class uses."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]            # /home/anhlq/Documents/2026-ltt
DATA_ROOT = ROOT / "FuseLinker2026" / "fuselinker"
RAW = ROOT / "fuselinker_plus" / "raw"
SPLITS = ("train", "valid", "test")


def dataset_dir(dataset: str) -> Path:
    return DATA_ROOT / dataset


def split_path(dataset: str, split: str) -> Path:
    d = dataset_dir(dataset)
    for ext in (".tsv", ".txt"):                       # kegg50k ships .txt
        p = d / f"{split}{ext}"
        if p.exists():
            return p
    raise FileNotFoundError(f"no {split}.tsv/.txt in {d}")


def read_split(dataset: str, split: str) -> list[tuple[str, str, str]]:
    rows = []
    with open(split_path(dataset, split)) as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            h, r, t = line.split("\t")
            rows.append((h, r, t))
    return rows


def first_appearance_order(splits: list[list[tuple[str, str, str]]]) -> list[str]:
    """Replicates common/data_loader.py Data.generate_dictionary:
    iterate concat(train, valid, test) row by row, head before tail, first appearance wins."""
    seen: dict[str, int] = {}
    for rows in splits:
        for h, _, t in rows:
            if h not in seen:
                seen[h] = len(seen)
            if t not in seen:
                seen[t] = len(seen)
    return list(seen)


def node_order(dataset: str) -> list[str]:
    return first_appearance_order([read_split(dataset, s) for s in SPLITS])


def md5_file(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)
