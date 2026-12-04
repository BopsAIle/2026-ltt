"""Dump FL++ final node embeddings + relation weights from a checkpoint (copy of the flpp branch of
research_notes/.../data_local_mining/dump_ranks.py; no ranking).  usage: dump_emb.py DATASET RUN_DIR OUT.pt"""
import os, sys
from argparse import Namespace
import numpy as np, torch
ROOT = "/home/anhlq/Documents/2026-ltt"; sys.path.insert(0, ROOT)
os.environ.setdefault("DGLBACKEND", "pytorch")
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.set_num_threads(int(os.environ.get("NT", "8")))
ds, path, out = sys.argv[1:4]
from fuselinker_plus import data as fdata
from fuselinker_plus import evaluate as fev
from fuselinker_plus.train import EvalContext, build_model, embed_all
kg = fdata.load_kg(ds)
ckpt = torch.load(f"{path}/best.pt", map_location="cpu", weights_only=False)
args = Namespace(**ckpt["args"])
gt, _ = fdata.load_graphtext_embedding(kg.data_dir, kg.num_nodes, args.encoder, "full", None, args.embedding_tag)
nm, _ = fdata.load_name_embedding(kg.data_dir, kg.num_nodes, args.encoder, None, args.embedding_tag)
m = build_model(args, kg, gt, nm)
if hasattr(m, "remove_auxiliary_heads"): m.remove_auxiliary_heads()
miss, unexp = m.load_state_dict(ckpt["state_dict"], strict=False)
if miss or unexp: raise RuntimeError(f"mismatch {miss} {unexp}")
if len(sys.argv) > 4:   # optional name-embedding override (e.g. stripped profiles). name_table is in the state_dict,
    # so overwrite the changed rows AFTER loading, normalised with the ORIGINAL file's global min-max (model.normalize_input).
    nm0 = np.asarray(nm, np.float32); new = np.load(sys.argv[4]).astype(np.float32)
    rows = np.where(np.abs(new - nm0).max(1) > 0)[0]
    lo, hi = nm0.min(), nm0.max(); W = m.name_table.weight.data
    chk = torch.as_tensor((nm0[:1000] - lo) / (hi - lo + 1e-12))
    print("ckpt name_table == minmax(file):", torch.allclose(W[:1000].float(), chk, atol=1e-5), "args.input_norm", getattr(args, "input_norm", "minmax"))
    W[torch.as_tensor(rows)] = torch.as_tensor((new[rows] - lo) / (hi - lo + 1e-12), dtype=W.dtype)
    print("name override", sys.argv[4], "rows", len(rows))
m = m.to(DEV)
ctx = EvalContext(kg, DEV, bool(getattr(args, "use_ppr", 0)), full_graphtext_emb=gt, oof_tables=None,
                  need_compact=bool(getattr(args, "full_1vsall", 0)),
                  rel_balance_alpha=float(getattr(args, "rel_balance_alpha", 0.5)))
emb, _, _ = embed_all(m, args, ctx, DEV, kg.num_nodes)
w = m.relation_weights.detach()
torch.save({"emb": emb.detach().cpu(), "w": w.cpu()}, out)
if os.environ.get("CHECK"):
    r = fev.full_ranks(emb.detach(), w, kg.test_data, kg.total_data, 512, known=ctx.known)
    print(ds, "test MRR %.4f" % (1 / r).mean())
print("saved", out)
