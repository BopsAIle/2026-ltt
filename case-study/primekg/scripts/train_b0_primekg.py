"""Train the original FuseLinker (config B0) on PrimeKG through fuselinker_plus.train.main, unchanged
training recipe (250-edge sampled subgraphs, myutils.generate_sampled_graph_and_labels).

Two wrapper-only changes (no file in fuselinker_plus/ or FuseLinker2026/ is edited):
1. kg.valid_data -> 25k subset (same RandomState(42) index as FL++/KLaR); total_data (filter) untouched.
2. embed_all for model == "original" is replaced by an exact per-relation re-implementation of DGL
   RelGraphConv(regularizer='bdd'). DGL's bdd gathers one weight block per EDGE
   (6.5M edges x 24 x 16 x 16 floats ~ 160 GB), which cannot run on the full PrimeKG train graph on GPU
   or CPU. The re-implementation computes x @ W_r once per relation for all nodes and gathers by source;
   `--selftest` checks it matches DGL on a sampled subgraph.

Usage:
  python train_b0_primekg.py --selftest
  python train_b0_primekg.py <fuselinker_plus.train args...>
"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from fuselinker_plus import data as fdata
from fuselinker_plus import train as ftrain
from fuselinker_plus.fl_common import myutils

_orig_embed_all = ftrain.embed_all
_REL_INDEX = {}


@torch.no_grad()
def rgcn_bdd_forward(model, g, rel, norm, num_nodes, device):
    """Same output as model(g, ids, rel, norm) for the original LinkPredict, without per-edge weights."""
    layers = model.rgcn.layers
    ids = torch.arange(num_nodes, device=device).view(-1, 1)
    h = layers[0](g, ids, rel, norm)                       # EmbeddingLayer (ignores the graph)
    key = (id(g), num_nodes)
    if key not in _REL_INDEX:
        src, dst = g.edges()
        src, dst = src.to(device).long(), dst.to(device).long()
        r = rel.to(device).long()
        order = torch.argsort(r, stable=True)
        counts = torch.bincount(r, minlength=int(r.max()) + 1).tolist()
        _REL_INDEX.clear()
        _REL_INDEX[key] = (src[order], dst[order], order, counts)
    src_s, dst_s, order, counts = _REL_INDEX[key]
    nrm_s = norm.to(device).view(-1)[order].view(-1, 1)
    for L in layers[1:]:
        lin = L.linear_r
        nb, si, so = lin.num_bases, lin.submat_in, lin.submat_out
        hv = h.view(num_nodes, nb, si)
        out = torch.zeros(num_nodes, lin.out_size, device=device, dtype=h.dtype)
        off = 0
        for r_id, c in enumerate(counts):
            if c == 0:
                continue
            Wr = lin.W[r_id].view(nb, si, so)
            y = torch.einsum("nbi,bio->nbo", hv, Wr).reshape(num_nodes, -1)
            s, d, nn_ = src_s[off : off + c], dst_s[off : off + c], nrm_s[off : off + c]
            out.index_add_(0, d, y[s] * nn_)
            off += c
        if L.layer_norm:
            out = L.layer_norm_weight(out)
        if L.bias:
            out = out + L.h_bias
        if L.self_loop:
            out = out + h @ L.loop_weight
        if L.activation:
            out = L.activation(out)
        h = L.dropout(out)
    return h


def embed_all_b0(model, args, ctx, device, num_nodes):
    if args.model != "original":
        return _orig_embed_all(model, args, ctx, device, num_nodes)
    model.eval()
    return rgcn_bdd_forward(model, ctx.graph, ctx.rel, ctx.norm, num_nodes, device), None, None


def selftest():
    dev = torch.device("cuda")
    args = ftrain.build_parser().parse_args(
        ["--config", "B0", "--data", "primekg", "--encoder", "pubmedbert", "--num_hidden_layers", "2", "--w", "0.75"]
    )
    args = ftrain.apply_config(args)
    kg = fdata.load_kg("primekg")
    gt, _ = fdata.load_graphtext_embedding(kg.data_dir, kg.num_nodes, "pubmedbert", "full", None, "rich")
    nm, _ = fdata.load_name_embedding(kg.data_dir, kg.num_nodes, "pubmedbert", None, "rich")
    model = ftrain.build_model(args, kg, gt, nm).to(dev).eval()
    sub = kg.train_data[np.random.RandomState(0).choice(len(kg.train_data), 50_000, replace=False)]
    g, rel, norm = fdata.build_train_graph(kg.num_nodes, kg.num_rels, sub)
    g, rel, norm = g.to(dev), rel.to(dev), norm.to(dev)
    with torch.no_grad():
        ref = model(g, torch.arange(kg.num_nodes, device=dev).view(-1, 1), rel, norm)
    got = rgcn_bdd_forward(model, g, rel, norm, kg.num_nodes, dev)
    diff = (ref - got).abs().max().item()
    print(f"selftest: max|dgl - per-relation| = {diff:.3e}  (scale {ref.abs().max().item():.3e})")
    assert diff < 1e-4, diff


def main(argv):
    ftrain.embed_all = embed_all_b0
    kg = fdata.load_kg("primekg")
    idx = np.random.RandomState(42).choice(len(kg.valid_data), 25_000, replace=False)
    kg.valid_data = kg.valid_data[idx]
    print(f"[wrapper] valid_data -> {len(kg.valid_data)} (RandomState(42) subset); total_data {len(kg.total_data)}",
          flush=True)
    args = ftrain.build_parser().parse_args(argv)
    ftrain.main(args)


if __name__ == "__main__":
    if sys.argv[1:] == ["--selftest"]:
        selftest()
    else:
        main(sys.argv[1:])
