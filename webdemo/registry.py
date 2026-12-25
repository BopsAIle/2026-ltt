"""Nạp checkpoint BioTriMoE (FuseLinker-MoE) và chấm điểm, mỗi lúc giữ một dataset.

PrimeKG một mình đã chiếm 7,9 GiB VRAM, nên giữ nhiều dataset cùng lúc là rủi
ro không cần thiết cho một demo.
"""
from __future__ import annotations

import gc
import os
import pathlib
import threading
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from webdemo.bundle import KGBundle, bundle_from_kg
from webdemo.graphindex import GraphIndex
from webdemo.labels import NodeLabels

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
CKPT_DIR = REPO_ROOT / "fuselinker_moe" / "out" / "ckpts"

DATASETS: tuple[str, ...] = ("kegg50k", "hetionet_aligned", "suppkg_v1", "primekg")

# Checkpoint BioTriMoE đặt tên theo bộ dữ liệu rút gọn, còn API và
# `fuselinker_plus.data.load_kg` dùng tên thư mục dataset.
CKPT_STEM: dict[str, str] = {
    "kegg50k": "kegg50k",
    "hetionet_aligned": "hetionet",
    "suppkg_v1": "suppkg",
    "primekg": "primekg",
}


def checkpoint_path(dataset: str, seed: int = 42) -> pathlib.Path:
    """`fuselinker_moe/out/ckpts/<stem>_pubmedbert_s<seed>.pt`.

    PrimeKG chỉ có seed 42; ba bộ còn lại có 42/43/44.
    """
    stem = CKPT_STEM.get(dataset, dataset)
    return CKPT_DIR / f"{stem}_pubmedbert_s{seed}.pt"


def available_datasets(seed: int = 42) -> list[dict]:
    """Dataset nào có checkpoint, không nạp model."""
    out = []
    for name in DATASETS:
        ckpt = checkpoint_path(name, seed)
        out.append(
            {"name": name, "available": ckpt.is_file(), "checkpoint": str(ckpt)}
        )
    return out


@dataclass
class LoadedDataset:
    name: str
    model: Any
    bundle: KGBundle
    index: GraphIndex
    labels: NodeLabels
    ctx: dict
    blend: float
    device: str
    checkpoint_mtime: float


class Registry:
    def __init__(self, device: str = "cuda:0", seed: int = 42):
        self.device = device if torch.cuda.is_available() else "cpu"
        self.seed = seed
        self._loaded: LoadedDataset | None = None
        # FastAPI chạy các handler đồng bộ trong threadpool, nên hai request
        # cùng lúc đều có thể vào `get`. Thiếu khoá thì cả hai cùng nạp, và máy
        # giữ hai bản checkpoint trên GPU — PrimeKG một bản đã 7,9 GiB.
        self._lock = threading.RLock()

    @property
    def loaded_name(self) -> str | None:
        return self._loaded.name if self._loaded is not None else None

    def _load_checkpoint(self, ckpt, device, dataset):
        """Nạp checkpoint BioTriMoE. Tách riêng để test thay được mà không cần GPU.

        Dùng thẳng `MoEScorer` của case study để mô hình được dựng đúng y như khi
        lấy số trong bài báo (gồm cả `set_graphtext_embeddings` trên bảng văn bản
        đầy đủ và `prepare(drop_edge=0)`).
        """
        # Nhập ở đây chứ không ở đầu file: nó kéo theo torch/dgl và cả dataset.
        from fuselinker_moe.case_studies.moe_scorer import MoEScorer
        from fuselinker_plus import data as fdata

        # `MoEScorer` tự kiểm tra `args["data"]` của checkpoint trùng `kg.data_dir`,
        # nên chỗ này không cần mở checkpoint thêm một lần chỉ để đọc tên dataset.
        kg = fdata.load_kg(dataset)
        scorer = MoEScorer(ckpt, kg, device)
        return scorer.model, kg, float(scorer.summary["path_blend"]), scorer.ctx

    def get(self, dataset: str) -> LoadedDataset:
        if dataset not in DATASETS:
            raise KeyError(f"dataset không hợp lệ: {dataset!r}")

        with self._lock:
            if self._loaded is not None and self._loaded.name == dataset:
                return self._loaded

            ckpt = checkpoint_path(dataset, self.seed)
            if not ckpt.is_file():
                raise FileNotFoundError(f"thiếu checkpoint: {ckpt}")

            self._release()

            device = torch.device(self.device)
            model, kg, blend, ctx = self._load_checkpoint(ckpt, device, dataset)

            bundle = bundle_from_kg(kg, dataset)
            self._loaded = LoadedDataset(
                name=dataset,
                model=model,
                bundle=bundle,
                index=GraphIndex(bundle),
                labels=NodeLabels(bundle),
                ctx=ctx,
                blend=float(blend),
                device=str(device),
                checkpoint_mtime=os.path.getmtime(ckpt),
            )
            return self._loaded

    def _release(self) -> None:
        if self._loaded is None:
            return
        self._loaded = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    @torch.no_grad()
    def score(self, loaded: LoadedDataset, q: int, r: int, side: int) -> np.ndarray:
        """Điểm của mọi node cho truy vấn. side=1 hỏi tail `(q,r,?)`, side=0 hỏi head `(?,r,q)`."""
        device = torch.device(loaded.device)
        rel = int(r) if int(side) == 1 else int(r) + loaded.bundle.num_rels
        q_e = torch.tensor([int(q)], dtype=torch.long, device=device)
        q_r = torch.tensor([rel], dtype=torch.long, device=device)
        # Cùng khoá với `get`: không chấm điểm trên dataset đang bị thay.
        with self._lock:
            logits = loaded.model.score_all(q_e, q_r, loaded.ctx)
            return logits[0].detach().float().cpu().numpy().astype(np.float64)
