"""Dump per-query full filtered test ranks of the newest KLaR checkpoints (klar/output_v2) so that
supplementary tables (degree by query node) can be computed exactly like for FL++ v2.

Output: fuselinker_v2/out/klar_ranks/<ds>__klar_<enc>_s<seed>.npz with
  triples [E,3] (KLaR test order), ranks [2E] (0..E-1 head queries (?,r,t), E..2E-1 tail queries (h,r,?)).
Usage: FuseLinker2026/.venv/bin/python fuselinker_v2/supp_scripts/klar_ranks.py kegg50k,hetionet_aligned,suppkg_v1 pubmedbert
"""
import os
import sys

import numpy as np
import torch

ROOT = "/home/anhlq/Documents/2026-ltt"
sys.path.insert(0, ROOT)
sys.path.insert(0, f"{ROOT}/klar")
from klar.model.klar_net import KLaRLightningModule  # noqa: E402

DEV = "cuda"
OUT = f"{ROOT}/fuselinker_v2/out/klar_ranks"
os.makedirs(OUT, exist_ok=True)
datasets = sys.argv[1].split(",")
enc = sys.argv[2] if len(sys.argv) > 2 else "pubmedbert"

for ds in datasets:
    pro = f"{ROOT}/klar/data/{ds}/pro_data"
    tp, ap_ = torch.load(f"{pro}/train_triples.pt"), torch.load(f"{pro}/all_true_triples.pt")
    test_pt = torch.load(f"{pro}/test_triples.pt")
    temb = torch.load(f"{pro}/text_emb_{enc}.pt")
    nrel = sum(1 for l in open(f"{pro}/relation2id.txt") if l.strip())
    nent = temb.shape[0]
    for sd in (42, 43, 44):
        ck = f"{ROOT}/klar/output_v2/{ds}/KLaR_{enc}_E64_K4_seed{sd}/best_model.pt"
        if not os.path.exists(ck):
            print("missing", ck)
            continue
        mm = KLaRLightningModule(num_entities=nent, num_relations=nrel, text_embeddings=temb,
                                 train_triples=tp, all_true_triples=ap_).to(DEV)
        st = torch.load(ck, map_location=DEV)
        for k in ("edge_src", "edge_dst", "edge_rel", "segment_ids"):
            if k in st and hasattr(mm, k):
                assert st[k].numel() == getattr(mm, k).numel()
                st[k] = getattr(mm, k)
        mm.load_state_dict(st)
        mm.eval()
        with torch.no_grad():
            z, _, _ = mm.compute_entity_representations()
            o = []
            for s in range(0, len(test_pt), 1024):
                o.extend(mm._evaluate_filtered_batch(test_pt[s:s + 1024].to(DEV), z))
        r = np.asarray(o, dtype=np.float64).reshape(-1, 2)  # col 0 = tail rank, col 1 = head rank
        ranks = np.concatenate([r[:, 1], r[:, 0]])
        np.savez_compressed(f"{OUT}/{ds}__klar_{enc}_s{sd}.npz", triples=test_pt.numpy(), ranks=ranks)
        print(f"{ds} klar {enc} s{sd}: test MRR {(1 / ranks).mean():.4f} MR {ranks.mean():.1f}", flush=True)
        del mm
        torch.cuda.empty_cache()
