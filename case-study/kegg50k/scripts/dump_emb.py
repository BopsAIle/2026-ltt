"""Dump FL++ (emb, w) and KLaR z for the selected variant (env CS_VARIANT=orig|all|cur) into variant.EMB.

usage (from /home/anhlq/Documents/2026-ltt, DGL env):
  CS_VARIANT=all FuseLinker2026/.venv/bin/python case-study/kegg50k/scripts/dump_emb.py flpp,klar
FL++ entities are encoded on the variant's own train graph (all: Kegg50k train+valid+test) with the
'full' graph-text table of the variant's data dir, exactly as dump_ranks.py does for the original runs.
Also prints the filtered test MRR on Kegg50k test (meaningful only for orig/cur; for 'all' the test
triples are in the training graph, so it is just a fit check).
"""
import os, sys
from argparse import Namespace
import numpy as np, torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import variant as V
sys.path.insert(0, V.ROOT)
os.environ.setdefault("DGLBACKEND", "pytorch")
from fuselinker_plus import data as fdata
from fuselinker_plus import evaluate as fev

DEV = torch.device("cuda")
models = sys.argv[1].split(",") if len(sys.argv) > 1 else ["flpp", "klar"]
kg = fdata.load_kg(V.KG)
os.makedirs(V.EMB, exist_ok=True)
print(f"variant={V.VARIANT} data={kg.data_dir} train={len(kg.train_data)} -> {V.EMB}")

if "flpp" in models:
    from fuselinker_plus.train import EvalContext, build_model, embed_all
    for sd in (42, 43, 44):
        path = V.FLPP_RUNS.format(sd=sd)
        ckpt = torch.load(f"{path}/best.pt", map_location="cpu", weights_only=False)
        args = Namespace(**ckpt["args"])
        assert os.path.normpath(fdata.resolve_data_dir(args.data)) == os.path.normpath(kg.data_dir), (args.data, kg.data_dir)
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
        torch.save({"emb": emb.cpu(), "w": w.cpu()}, f"{V.EMB}/kegg50k__flpp_s{sd}_emb.pt")
        r = fev.full_ranks(emb, w, kg.test_data, kg.total_data, 512, known=ctx.known)
        print(f"flpp s{sd}: it {ckpt['iteration']} | Kegg50k test MRR {(1 / np.asarray(r)).mean():.4f}", flush=True)

if "klar" in models:
    sys.path.insert(0, f"{V.ROOT}/klar")
    from klar.model.klar_net import KLaRLightningModule
    pro = V.KLAR_PRO
    tp, ap_ = torch.load(f"{pro}/train_triples.pt"), torch.load(f"{pro}/all_true_triples.pt")
    test_pt = torch.load(f"{pro}/test_triples.pt")
    assert np.array_equal(tp.numpy(), kg.train_data), "KLaR train triples != FL++ train triples"
    temb = torch.load(f"{pro}/text_emb_pubmedbert.pt")
    nrel = sum(1 for l in open(f"{pro}/relation2id.txt") if l.strip())
    for sd in (42, 43, 44):
        mm = KLaRLightningModule(num_entities=kg.num_nodes, num_relations=nrel, text_embeddings=temb,
                                 train_triples=tp, all_true_triples=ap_).to(DEV)
        st = torch.load(V.KLAR_CKPT.format(sd=sd), map_location=DEV)
        for k in ("edge_src", "edge_dst", "edge_rel", "segment_ids"):
            if k in st and hasattr(mm, k):
                assert st[k].numel() == getattr(mm, k).numel(); st[k] = getattr(mm, k)
        mm.load_state_dict(st); mm.eval()
        with torch.no_grad():
            z, _, _ = mm.compute_entity_representations()
            torch.save({"z": z.cpu()}, f"{V.EMB}/kegg50k__klar_s{sd}_z.pt")
            o = []
            for s in range(0, len(test_pt), 1024):
                o.extend(mm._evaluate_filtered_batch(test_pt[s:s + 1024].to(DEV), z))
        print(f"klar s{sd}: Kegg50k test MRR {(1 / np.asarray(o, dtype=np.float64)).mean():.4f}", flush=True)
