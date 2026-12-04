"""The ONE place that puts the original FuseLinker code on sys.path.

Everything in fuselinker_plus that needs `Data`, `myutils` or the original
`LinkPredict` / `TextEmbeddingAutoencoder` imports it from here:

    from fuselinker_plus.fl_common import Data, myutils, orig_model, resolve_data_dir

The original code (ROOT/FuseLinker2026/fuselinker/) is only read, never edited.
`task_node_mask/model.py` is loaded under the module name
`fuselinker_orig_model` so it can never shadow `fuselinker_plus.model`.
"""
from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

os.environ.setdefault("DGLBACKEND", "pytorch")

ROOT = Path(__file__).resolve().parents[1]                  # /home/anhlq/Documents/2026-ltt
FUSELINKER_DIR = ROOT / "FuseLinker2026" / "fuselinker"
COMMON_DIR = FUSELINKER_DIR / "common"
TASK_NODE_MASK_DIR = FUSELINKER_DIR / "task_node_mask"
PLUS_DIR = ROOT / "fuselinker_plus"
DEFAULT_RUNS_DIR = PLUS_DIR / "runs"
DEFAULT_RESULTS_CSV = PLUS_DIR / "results" / "results.csv"

if str(COMMON_DIR) not in sys.path:
    sys.path.insert(0, str(COMMON_DIR))

import myutils  # noqa: E402  (FuseLinker2026/fuselinker/common/myutils.py)
from data_loader import Data  # noqa: E402
from paths import resolve_data_dir  # noqa: E402


def _load_orig_model():
    name = "fuselinker_orig_model"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, TASK_NODE_MASK_DIR / "model.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


orig_model = _load_orig_model()

__all__ = [
    "ROOT", "FUSELINKER_DIR", "PLUS_DIR", "DEFAULT_RUNS_DIR", "DEFAULT_RESULTS_CSV",
    "myutils", "Data", "resolve_data_dir", "orig_model",
]
