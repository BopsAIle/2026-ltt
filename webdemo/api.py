"""API của web demo: dự đoán, tìm node, lân cận, đường đi, truy vấn mẫu."""
from __future__ import annotations

import pathlib
import time
from dataclasses import asdict
from typing import Any, Callable

from fastapi import FastAPI, HTTPException, Query
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from webdemo.baselines import BASELINES
from webdemo.cache import PredictionCache
from webdemo.examples import EXAMPLES
from webdemo.paths import shortest_path
from webdemo.predict import attach_baseline_ranks, rank_candidates
from webdemo.registry import LoadedDataset, Registry, available_datasets

STATIC_DIR = pathlib.Path(__file__).resolve().parent / "static"
DEFAULT_CACHE = pathlib.Path(__file__).resolve().parent / "cache.sqlite"
MAX_K = 200


class PredictRequest(BaseModel):
    head: int
    relation: int
    side: int = Field(default=1, ge=0, le=1)
    k: int = 20
    hide_train: bool = True
    baselines: bool = False


def create_app(
    registry: Any | None = None,
    cache: PredictionCache | None = None,
    dataset_lister: Callable[[], list[dict]] | None = None,
) -> FastAPI:
    registry = registry if registry is not None else Registry()
    cache = cache if cache is not None else PredictionCache(DEFAULT_CACHE)
    dataset_lister = dataset_lister or available_datasets

    app = FastAPI(title="PrismLink-Lite demo")

    def load(dataset: str) -> LoadedDataset:
        try:
            return registry.get(dataset)
        except KeyError:
            raise HTTPException(404, f"không có dataset {dataset!r}")
        except FileNotFoundError as exc:
            raise HTTPException(404, str(exc))

    def check_node(loaded: LoadedDataset, node: int, field: str) -> int:
        if not 0 <= node < loaded.bundle.num_nodes:
            raise HTTPException(
                422, f"{field}={node} ngoài phạm vi 0..{loaded.bundle.num_nodes - 1}"
            )
        return node

    def node_payload(loaded: LoadedDataset, node: int) -> dict:
        return {
            "node": node,
            "entity_id": loaded.bundle.entity_ids[node],
            "name": loaded.labels.display(node),
            "type": loaded.labels.node_type(node),
            "degree": int(loaded.index.degree[node]),
        }

    @app.get("/api/datasets")
    def get_datasets() -> dict:
        return {"datasets": dataset_lister(), "loaded": registry.loaded_name}

    @app.get("/api/{dataset}/relations")
    def get_relations(dataset: str) -> list[dict]:
        loaded = load(dataset)
        return [
            {"index": i, "name": name}
            for i, name in enumerate(loaded.bundle.relation_names)
        ]

    @app.get("/api/{dataset}/nodes")
    def get_nodes(dataset: str, q: str = "", limit: int = Query(default=20, ge=1, le=200)) -> list[dict]:
        loaded = load(dataset)
        return [node_payload(loaded, i) for i in loaded.labels.search(q, limit=limit)]

    @app.post("/api/{dataset}/predict")
    def post_predict(dataset: str, req: PredictRequest) -> dict:
        loaded = load(dataset)
        check_node(loaded, req.head, "head")
        if not 0 <= req.relation < loaded.bundle.num_rels:
            raise HTTPException(
                422,
                f"relation={req.relation} ngoài phạm vi 0..{loaded.bundle.num_rels - 1}",
            )
        k = max(0, min(int(req.k), MAX_K))

        key = (
            dataset,
            req.head,
            req.relation,
            req.side,
            k,
            req.hide_train,
            req.baselines,
            loaded.checkpoint_mtime,
        )
        started = time.perf_counter()
        cached = cache.get(key)
        if cached is not None:
            return {
                "query": _query_payload(loaded, req, k),
                "candidates": cached,
                "elapsed_ms": round((time.perf_counter() - started) * 1000, 2),
                "cached": True,
            }

        scores = registry.score(loaded, req.head, req.relation, req.side)
        cands = rank_candidates(
            scores,
            loaded.index,
            loaded.labels,
            req.head,
            req.relation,
            req.side,
            k=k,
            hide_train=req.hide_train,
        )
        if req.baselines and cands:
            attach_baseline_ranks(
                cands,
                {
                    name: fn(loaded.index, req.head, req.relation, req.side)
                    for name, fn in BASELINES.items()
                },
            )
        payload = [asdict(c) for c in cands]
        cache.put(key, payload)
        return {
            "query": _query_payload(loaded, req, k),
            "candidates": payload,
            "elapsed_ms": round((time.perf_counter() - started) * 1000, 2),
            "cached": False,
        }

    def _query_payload(loaded: LoadedDataset, req: PredictRequest, k: int) -> dict:
        return {
            "dataset": loaded.name,
            "head": node_payload(loaded, req.head),
            "relation": loaded.bundle.relation_names[req.relation],
            "relation_index": req.relation,
            "side": req.side,
            "asks_for": "tail" if req.side == 1 else "head",
            "k": k,
        }

    @app.get("/api/{dataset}/neighborhood")
    def get_neighborhood(
        dataset: str, node: int, limit: int = Query(default=50, ge=1, le=500)
    ) -> dict:
        loaded = load(dataset)
        check_node(loaded, node, "node")
        edges = loaded.index.neighbors(node, limit=limit)
        seen = {node}
        for e in edges:
            seen.add(e["h"])
            seen.add(e["t"])
        return {
            "nodes": [node_payload(loaded, i) for i in sorted(seen)],
            "edges": [
                {
                    "h": e["h"],
                    "t": e["t"],
                    "relation": loaded.bundle.relation_names[e["r"]],
                    "relation_index": e["r"],
                    "split": e["split"],
                }
                for e in edges
            ],
        }

    @app.get("/api/{dataset}/path")
    def get_path(
        dataset: str, src: int, dst: int, max_hops: int = Query(default=3, ge=1, le=4)
    ) -> dict:
        loaded = load(dataset)
        check_node(loaded, src, "src")
        check_node(loaded, dst, "dst")
        found = shortest_path(loaded.index, src, dst, max_hops=max_hops)
        if found is None:
            return {"path": None}
        return {
            "path": [
                {
                    "h": e["h"],
                    "t": e["t"],
                    "relation": loaded.bundle.relation_names[e["r"]],
                    "head_name": loaded.labels.display(e["h"]),
                    "tail_name": loaded.labels.display(e["t"]),
                }
                for e in found
            ]
        }

    @app.get("/api/{dataset}/examples")
    def get_examples(dataset: str) -> list[dict]:
        loaded = load(dataset)
        entity_to_index = {e: i for i, e in enumerate(loaded.bundle.entity_ids)}
        rel_to_index = {r: i for i, r in enumerate(loaded.bundle.relation_names)}
        out = []
        for ex in EXAMPLES.get(dataset, []):
            head = entity_to_index.get(ex["head_id"])
            relation = rel_to_index.get(ex["relation"])
            if head is None or relation is None:
                continue
            out.append(
                {
                    "label": ex["label"],
                    "head": head,
                    "head_name": loaded.labels.display(head),
                    "relation": relation,
                    "relation_name": ex["relation"],
                    "side": ex["side"],
                }
            )
        return out

    if STATIC_DIR.is_dir():
        app.mount("/", StaticFiles(directory=str(STATIC_DIR), html=True), name="static")

    return app
