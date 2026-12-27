"""Shared utilities for KLaR-protocol candidate-restricted link prediction baselines."""
from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / "FuseLinker2026" / "fuselinker"
PHRASES_YAML = ROOT / "fuselinker_plus" / "embeddings" / "relation_phrases.yaml"
CAND_DIR = ROOT / "baselines_llm" / "candidates"
RESULTS_DIR = ROOT / "baselines_llm" / "results"

DATASETS = ("kegg50k", "hetionet_aligned", "suppkg_v1", "primekg")

DATASET_DISPLAY = {
    "kegg50k": "KEGG50k",
    "hetionet_aligned": "Hetionet",
    "suppkg_v1": "SuppKG",
    "primekg": "PrimeKG",
}


def load_entity_names(ds: str) -> List[str]:
    """Return list[str] of length N mapping integer entity_id -> clean biomedical name."""
    d = DATA_ROOT / ds
    with open(d / "index2entity.pkl", "rb") as f:
        i2e = pickle.load(f)
    N = len(i2e)
    rich_path = d / "fp_names_rich.json"
    raw2name: Dict[str, str] = {}
    if rich_path.exists():
        with open(rich_path, "r", encoding="utf-8") as f:
            rich = json.load(f)
        for k, v in rich.items():
            if isinstance(v, dict) and "name" in v:
                raw2name[str(k)] = str(v["name"]).strip()
            else:
                raw2name[str(k)] = str(v).strip()
    names = []
    for i in range(N):
        raw = str(i2e[i])
        nm = raw2name.get(raw, raw)
        # Keep names compact (avoid overly long parentheticals blowing up 100-choice prompts)
        if len(nm) > 96:
            nm = nm[:93].rstrip() + "..."
        names.append(nm)
    return names


def load_relation_phrases(ds: str) -> Tuple[List[str], List[str]]:
    """Return (raw_rel_names, human_phrases) of length R for forward (head -> tail) queries."""
    d = DATA_ROOT / ds
    with open(d / "index2relation.pkl", "rb") as f:
        i2r = pickle.load(f)
    R = len(i2r)
    with open(PHRASES_YAML, "r", encoding="utf-8") as f:
        all_phrases = yaml.safe_load(f) or {}
    ds_phrases = all_phrases.get(ds, {})

    raw_names: List[str] = []
    phrases: List[str] = []
    for r in range(R):
        entry = i2r[r]
        r_name = entry[1] if isinstance(entry, (tuple, list)) and len(entry) >= 2 else str(entry)
        raw_names.append(r_name)
        spec = ds_phrases.get(r_name, {})
        if "sym" in spec:
            phrases.append(str(spec["sym"]))
        elif "out" in spec:
            phrases.append(str(spec["out"]))
        else:
            phrases.append(r_name.replace("_", " ").lower())
    return raw_names, phrases


def candidate_path(ds: str, n_cand: int = 100, n_queries: int = 3000) -> Path:
    return CAND_DIR / f"{ds}_ncand{n_cand}_n{n_queries}.npz"


def load_candidate_set(ds: str, n_cand: int = 100, n_queries: int = 3000) -> dict:
    p = candidate_path(ds, n_cand=n_cand, n_queries=n_queries)
    arr = np.load(p)
    meta_p = p.with_suffix(".meta.json")
    meta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.exists() else {}
    return {
        "triples": arr["triples"],        # (Q, 3) int64: [h, r, t]
        "candidates": arr["candidates"],  # (Q, N_cand) int64: shuffled candidate tail IDs
        "gt_pos": arr["gt_pos"],          # (Q,) int64: index in [0, N_cand) of ground-truth tail
        "meta": meta,
    }


def compute_ranking_metrics(scores: np.ndarray, gt_pos: np.ndarray) -> dict:
    """Compute MRR, Hits@1, Hits@3, Hits@10, MR (tie-aware: rank = 1 + gt + 0.5 * eq_other).

    Args:
        scores: (Q, N_cand) float array where higher is better.
        gt_pos: (Q,) int array with ground-truth column index in [0, N_cand).
    """
    scores = np.asarray(scores, dtype=np.float64)
    gt_pos = np.asarray(gt_pos, dtype=np.int64)
    Q, K = scores.shape
    gt_scores = scores[np.arange(Q), gt_pos][:, None]  # (Q, 1)
    greater = (scores > gt_scores).sum(axis=1)
    equal_other = (scores == gt_scores).sum(axis=1) - 1
    ranks = 1.0 + greater + 0.5 * equal_other  # (Q,)

    return {
        "num_queries": int(Q),
        "n_cand": int(K),
        "MRR": float(np.mean(1.0 / ranks)),
        "Hits@1": float(np.mean(ranks <= 1.0)),
        "Hits@3": float(np.mean(ranks <= 3.0)),
        "Hits@10": float(np.mean(ranks <= 10.0)),
        "MR": float(np.mean(ranks)),
        "ranks": ranks,
    }


def build_klar_json_prompt(
    head_name: str,
    rel_phrase: str,
    cand_names: List[str],
) -> Tuple[str, str]:
    """Build standardized zero-shot no-CoT JSON multiple-choice prompt (KLaR Sec. 4.1.5).

    Returns (system_msg, user_msg). Candidates are labeled '00'..'99' (for N_cand=100)
    so every option ID is exactly 2 digit tokens across Qwen3, LLaMA2, and DeepSeek.
    """
    system_msg = (
        "You are a biomedical knowledge graph link prediction engine. "
        "Given a head biomedical entity, a relation, and numbered candidate tail entities in JSON, "
        "select the single most biologically plausible tail entity ID. "
        "Do not explain or reason step by step. Output ONLY valid JSON: {\"answer\": \"XX\"}."
    )
    payload = {
        "task": "biomedical_link_prediction",
        "query": {
            "head": head_name,
            "relation": rel_phrase,
            "tail": "?",
        },
        "candidates": {f"{i:02d}": nm for i, nm in enumerate(cand_names)},
        "instruction": "Return JSON with key 'answer' set to the 2-digit candidate ID ('00' to '99').",
    }
    user_msg = json.dumps(payload, ensure_ascii=False)
    return system_msg, user_msg

