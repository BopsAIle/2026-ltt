"""FL++ v2 scorer for the KEGG case studies (variant CS_VARIANT=v2).

Rebuilds FuseLinkerV2 from fuselinker_v2/runs/kegg50k/pubmedbert_s{sd}_v2_best/best.pt exactly as
fuselinker_v2/train.py does for the final test evaluation (best state, Stage-3 pairwise blend, full graph-text
table), on the Kegg50k TRAIN graph. score(side, b) returns [B, N] scores; side 1 = predict tail (query = head,
q_r = r), side 0 = predict head (query = tail, q_r = r + R), i.e. the same convention as full_ranks().
"""
import os, sys
from argparse import Namespace
import numpy as np, torch

ROOT = "/home/anhlq/Documents/2026-ltt"
sys.path.insert(0, ROOT)
from fuselinker_plus import data as fdata
from fuselinker_v2.model import FuseLinkerV2, CompactRelationGraphV2
from fuselinker_v2.structural import StructuralPairwiseEngine

CKPT = f"{ROOT}/fuselinker_v2/runs/kegg50k/pubmedbert_s{{sd}}_v2_best/best.pt"


class V2Scorer:
    def __init__(self, sd, kg, dev):
        c = torch.load(CKPT.format(sd=sd), map_location="cpu", weights_only=False)
        a = Namespace(**c["args"]); self.summary = c["summary"]
        assert os.path.normpath(fdata.resolve_data_dir(a.data)) == os.path.normpath(kg.data_dir)
        N, R = kg.num_nodes, kg.num_rels
        gt, _ = fdata.load_graphtext_embedding(kg.data_dir, N, encoder=a.encoder, version="full", embedding_tag=a.embedding_tag)
        nm, _ = fdata.load_name_embedding(kg.data_dir, N, encoder=a.encoder, embedding_tag=a.embedding_tag)
        cg = CompactRelationGraphV2(N, R, kg.train_data, device=dev, rel_balance_alpha=0.5)
        se = StructuralPairwiseEngine(N, R, kg.train_data, nm, device=dev, knn_k=a.knn_k, ppr_alpha=a.ppr_alpha)
        m = FuseLinkerV2(num_nodes=N, num_rels=R, graphtext_embeddings=gt, name_embeddings=nm, train_degree=kg.train_degree,
                         compact_graph=cg, struct_engine=se, dim=a.dim, inter_dim=a.inter_dim, rgcn_layers=a.rgcn_layers,
                         num_bases=a.num_bases, dropout=a.dropout, ppr_alpha=a.ppr_alpha, ppr_k=a.ppr_k, input_norm=a.input_norm,
                         freeze_llm=bool(a.freeze_llm), use_struct_pairwise=bool(a.use_struct_pairwise), use_e_id=bool(a.use_e_id),
                         use_rotate=bool(a.use_rotate), use_cplx_id=bool(a.use_cplx_id)).to(dev)
        m.load_state_dict(c["state_dict"])
        m.set_pairwise_active(self.summary["pairwise_used"], blend=self.summary["pairwise_blend"])
        m.set_graphtext_embeddings(gt)
        m.eval(); self.m, self.R, self.dev = m, R, dev
        with torch.no_grad(): self.ctx = m.prepare()

    @torch.no_grad()
    def score(self, side, b):
        b = torch.as_tensor(b, device=self.dev, dtype=torch.long)
        if side == 0: q_e, q_r = b[:, 2], b[:, 1] + self.R
        else: q_e, q_r = b[:, 0], b[:, 1]
        return self.m.score_all(q_e, q_r, self.ctx).double()
