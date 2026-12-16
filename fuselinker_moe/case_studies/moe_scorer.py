"""Shared FL-MoE checkpoint loader and scorer for case studies."""
from __future__ import annotations

import os
import sys
from argparse import Namespace
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fuselinker_plus import data as fdata  # noqa: E402
from fuselinker_moe.model import FuseLinkerMoE, RelationGraph  # noqa: E402
from fuselinker_moe.path_expert import CompactPathEngine  # noqa: E402


class MoEScorer:
    """Rebuilds FuseLinkerMoE from a saved `.pt` checkpoint on `kg.train_data`."""

    def __init__(self, ckpt_path: str | Path, kg, device: torch.device | str = "cuda"):
        self.device = torch.device(device)
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        a = Namespace(**ckpt["args"])
        self.summary = ckpt["summary"]
        assert os.path.normpath(fdata.resolve_data_dir(a.data)) == os.path.normpath(kg.data_dir)

        N, R = kg.num_nodes, kg.num_rels
        gt, _ = fdata.load_graphtext_embedding(
            kg.data_dir, N, encoder=a.encoder, version="full", embedding_tag="rich"
        )
        nm, _ = fdata.load_name_embedding(
            kg.data_dir, N, encoder=a.encoder, embedding_tag="rich"
        )
        rg = RelationGraph(N, R, kg.train_data, device=self.device)
        pe = CompactPathEngine(N, R, kg.train_data, nm, device=self.device, use_ptype=bool(a.use_ptype))
        m = FuseLinkerMoE(
            num_nodes=N,
            num_rels=R,
            graphtext_embeddings=gt,
            name_embeddings=nm,
            train_degree=kg.train_degree,
            rel_graph=rg,
            path_engine=pe,
            dim=a.dim,
            rgcn_layers=a.rgcn_layers,
            num_bases=a.num_bases,
            dropout=a.dropout,
            use_ind_expert=bool(a.use_ind_expert),
            use_rotate_expert=bool(a.use_rotate_expert),
            fixed_router=bool(a.fixed_router),
            router_min=float(getattr(a, "router_min", 0.15)),
            homolog_impute=bool(getattr(a, "homolog_impute", 1)),
        ).to(self.device)
        m.load_state_dict(ckpt["state_dict"])
        blend = float(self.summary["path_blend"])
        m.set_path_active(blend > 0.0, blend=blend)
        m.set_graphtext_embeddings(gt)
        m.eval()
        self.model = m
        self.R = R
        with torch.no_grad():
            self.ctx = m.prepare(drop_edge=0.0)

    @torch.no_grad()
    def score_batch(self, side: int, triples_batch) -> torch.Tensor:
        b = torch.as_tensor(triples_batch, device=self.device, dtype=torch.long)
        if side == 0:
            q_e, q_r = b[:, 2], b[:, 1] + self.R
        else:
            q_e, q_r = b[:, 0], b[:, 1]
        return self.model.score_all(q_e, q_r, ctx=self.ctx).double()

    @torch.no_grad()
    def score_query(self, q_e: int, q_r: int) -> torch.Tensor:
        return self.model.score_all(
            torch.tensor([q_e], device=self.device, dtype=torch.long),
            torch.tensor([q_r], device=self.device, dtype=torch.long),
            ctx=self.ctx,
        )[0].double()
