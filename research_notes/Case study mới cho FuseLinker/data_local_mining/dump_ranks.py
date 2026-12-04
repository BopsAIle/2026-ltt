"""Dump full filtered test ranks (head queries then tail queries, half ties) for FL++/KLaR/Pop.
usage: dump_ranks.py DATASET MODEL TAG [run_dir_or_ckpt]
MODEL in flpp | klar | pop. Output: ranks/{DATASET}__{TAG}.npz (ranks, test)."""
import os, sys, time
from argparse import Namespace
import numpy as np, torch
ROOT = "/home/anhlq/Documents/2026-ltt"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ranks")
sys.path.insert(0, ROOT)
os.environ.setdefault("DGLBACKEND", "pytorch")
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.set_num_threads(int(os.environ.get("NT", "16")))
ds, model, tag = sys.argv[1], sys.argv[2], sys.argv[3]
path = sys.argv[4] if len(sys.argv) > 4 else None
from fuselinker_plus import data as fdata
from fuselinker_plus import evaluate as fev
kg = fdata.load_kg(ds)
test = np.asarray(kg.test_data)
t0 = time.time()
if model == "pop":
    N, R = kg.num_nodes, kg.num_rels
    tr = np.asarray(kg.train_data)
    cnt_t = np.zeros((R, N)); cnt_h = np.zeros((R, N))
    np.add.at(cnt_t, (tr[:, 1], tr[:, 2]), 1); np.add.at(cnt_h, (tr[:, 1], tr[:, 0]), 1)
    tails, heads = fev._known_index(kg.total_data)
    E = len(test); out = np.empty(2 * E)
    for side in (0, 1):
        cache = {}
        for i, (h, r, t) in enumerate(test.tolist()):
            s = cnt_h[r] if side == 0 else cnt_t[r]
            if r not in cache: cache[r] = np.sort(s)
            ss = cache[r]; ans = h if side == 0 else t; c = s[ans]
            lo, hi = np.searchsorted(ss, c, "left"), np.searchsorted(ss, c, "right")
            gt, eq = N - hi, hi - lo - 1
            kn = set(heads.get((r, t), ()) if side == 0 else tails.get((h, r), ())); kn.discard(ans)
            if kn:
                kv = s[list(kn)]; gt -= (kv > c).sum(); eq -= (kv == c).sum()
            out[side * E + i] = 1 + gt + eq / 2.0
    ranks = out
elif model == "flpp":
    from fuselinker_plus.train import EvalContext, build_model, embed_all
    ckpt = torch.load(f"{path}/best.pt", map_location="cpu", weights_only=False)
    args = Namespace(**ckpt["args"])
    gt, _ = fdata.load_graphtext_embedding(kg.data_dir, kg.num_nodes, args.encoder, "full", None, args.embedding_tag)
    nm, _ = fdata.load_name_embedding(kg.data_dir, kg.num_nodes, args.encoder, None, args.embedding_tag)
    m = build_model(args, kg, gt, nm)
    if hasattr(m, "remove_auxiliary_heads"): m.remove_auxiliary_heads()
    miss, unexp = m.load_state_dict(ckpt["state_dict"], strict=False)
    if miss or unexp: raise RuntimeError(f"mismatch {miss} {unexp}")
    m = m.to(DEV)
    ctx = EvalContext(kg, DEV, bool(getattr(args, "use_ppr", 0)), full_graphtext_emb=gt, oof_tables=None,
                      need_compact=bool(getattr(args, "full_1vsall", 0)),
                      rel_balance_alpha=float(getattr(args, "rel_balance_alpha", 0.5)))
    emb, _, _ = embed_all(m, args, ctx, DEV, kg.num_nodes)
    emb = emb.detach(); w = m.relation_weights.detach() if hasattr(m, "relation_weights") else m.w_relation.detach()
    torch.save({"emb": emb.cpu(), "w": w.cpu()}, f"{OUT}/{ds}__{tag}_emb.pt")
    ranks = fev.full_ranks(emb, w, kg.test_data, kg.total_data, 512, known=ctx.known)
elif model == "klar":
    base = f"{ROOT}/klar"; sys.path.insert(0, base)
    from klar.model.klar_net import KLaRLightningModule
    pro = f"{base}/data/{ds}/pro_data"
    enc = os.environ.get("ENC", "pubmedbert")
    train_pt = torch.load(f"{pro}/train_triples.pt"); test_pt = torch.load(f"{pro}/test_triples.pt")
    all_true = torch.load(f"{pro}/all_true_triples.pt")
    n_ent = sum(1 for l in open(f"{pro}/entity2id.txt") if l.strip())
    n_rel = sum(1 for l in open(f"{pro}/relation2id.txt") if l.strip())
    assert n_ent == kg.num_nodes and np.array_equal(test_pt.numpy(), test), "index/order mismatch"
    text_emb = torch.load(f"{pro}/text_emb_{enc}.pt")
    mm = KLaRLightningModule(num_entities=n_ent, num_relations=n_rel, text_embeddings=text_emb,
                             train_triples=train_pt, all_true_triples=all_true).to(DEV)
    sd = torch.load(path, map_location=DEV)
    for k in ("edge_src", "edge_dst", "edge_rel", "segment_ids"):
        if k in sd and hasattr(mm, k):
            assert sd[k].numel() == getattr(mm, k).numel(); sd[k] = getattr(mm, k)
    mm.load_state_dict(sd); mm.eval()
    with torch.no_grad():
        z, _, _ = mm.compute_entity_representations()
        torch.save({"z": z.cpu()}, f"{OUT}/{ds}__{tag}_z.pt")
        o = []
        for s in range(0, len(test_pt), 1024):
            o.extend(mm._evaluate_filtered_batch(test_pt[s:s + 1024].to(DEV), z))
    inter = np.asarray(o, dtype=np.float64).reshape(-1, 2)
    ranks = np.concatenate([inter[:, 1], inter[:, 0]])
np.savez(f"{OUT}/{ds}__{tag}.npz", ranks=ranks, test=test)
print(ds, tag, "MRR %.4f H@10 %.4f n=%d  %.0fs" % ((1 / ranks).mean(), (ranks <= 10).mean(), len(ranks), time.time() - t0))
