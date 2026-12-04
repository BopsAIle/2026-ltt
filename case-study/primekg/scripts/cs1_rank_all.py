"""Step 2: rank every case-study query for every model.

Triples = full-test c2 (one endpoint unseen) U c3 (both unseen) U the 50k test subset used in the paper.
Queries = both directions. Output ranks/<model>.npz with
  tidx (row of kg.test_data), side (0 head query, 1 tail query), full (full filtered rank), tc (type-constrained).

usage: cs1_rank_all.py flpp,klar,klarnn,text,pop,b0   (default: all but b0)
"""
import sys
import time

import numpy as np
import torch

sys.path.insert(0, "/home/anhlq/Documents/2026-ltt/case-study/primekg/scripts")
import cs1_common as C
from fuselinker_plus import evaluate as fev

kg = C.get_kg()
te = kg.test_data
m = fev.slice_masks(te, kg.seen)
tidx = np.union1d(np.where(m["c2_one_seen"] | m["c3_both_unseen"])[0], kg.test_sub_idx)
Q = C.make_queries(te[tidx])
side = Q[:, 3]
tid_q = np.concatenate([tidx, tidx])
np.savez(f"{C.RANKS}/_queries.npz", tidx=tid_q, side=side, Q=Q)
print(f"{len(tidx)} triples, {len(Q)} queries", flush=True)

which = sys.argv[1].split(",") if len(sys.argv) > 1 else ["flpp", "klar", "klarnn", "text", "pop"]


def save(name, full, tc, extra=None):
    np.savez(f"{C.RANKS}/{name}.npz", tidx=tid_q, side=side, full=full, tc=tc, **(extra or {}))
    c2 = np.concatenate([m["c2_one_seen"][tidx]] * 2)
    print(f"{name}: c2 MRR full {C.mrr(full[c2]):.4f} tc {C.mrr(tc[c2]):.4f}", flush=True)


for enc in C.ENCODERS:
    name_unit = None
    if "flpp" in which:
        t0 = time.time()
        emb, w, meta = C.load_flpp(enc)
        full, tc = C.rank_queries(C.distmult_score_fn(emb, w), Q, batch=1024)
        save(f"flpp_{enc}", full, tc)
        del emb, w
        torch.cuda.empty_cache()
    if "klar" in which or "klarnn" in which:
        k = C.KLaR(enc)
        if "klar" in which:
            full, tc = C.rank_queries(k.score_fn(), Q, batch=256)
            save(f"klar_{enc}", full, tc)
        if "klarnn" in which:
            # sanity: query-side scorer with the original z == the model's own scorer
            qq = torch.as_tensor(Q[:64, 0], device=C.DEV)
            rr = torch.as_tensor(Q[:64, 1], device=C.DEV)
            with torch.no_grad():
                for sd in (0, 1):
                    a = k.score_fn()(qq, rr, sd)
                    b = k.score_fn_query_side(k.z_orig)(qq, rr, sd)
                    assert torch.allclose(a, b, atol=1e-4), (sd, (a - b).abs().max())
            name_unit = C.load_name_rich(enc)
            nn_map = k.apply_nn_text(name_unit)
            # answer unseen -> substitute everywhere (the answer needs a representation as candidate);
            # answer seen   -> substitute the query node only, so copies of seen nodes do not compete as candidates
            full_both, tc_both = C.rank_queries(k.score_fn(), Q, batch=256)
            z_nn = k.z_all.clone()
            k.reset()
            full_q, tc_q = C.rank_queries(k.score_fn_query_side(z_nn), Q, batch=256)
            a_seen = kg.seen[Q[:, 2]]
            full = np.where(a_seen, full_q, full_both)
            tc = np.where(a_seen, tc_q, tc_both)
            u = np.array(list(nn_map.keys()))
            save(f"klarnn_{enc}", full, tc, {"nn_u": u, "nn_s": np.array([nn_map[x] for x in u]),
                                             "full_both": full_both, "full_qside": full_q})
        del k
        torch.cuda.empty_cache()
    if "text" in which:
        name_unit = name_unit if name_unit is not None else C.load_name_rich(enc)
        full, tc = C.rank_queries(C.text_score_fn(name_unit), Q, batch=1024)
        save(f"text_{enc}", full, tc)
    del name_unit
    torch.cuda.empty_cache()

if "pop" in which:
    full, tc = C.rank_queries(C.pop_score_fn(), Q, batch=1024)
    save("pop", full, tc)

if "b0" in which:
    import train_b0_primekg as B
    from fuselinker_plus import train as ftrain

    ftrain.embed_all = B.embed_all_b0
    emb, w, meta = C.load_flpp("pubmedbert", run_dir=f"{C.CS}/runs/B0_pubmedbert/seed42")
    torch.save({"emb": emb.cpu(), "w": w.cpu(), "meta": meta}, f"{C.CACHE}/b0_pubmedbert.pt")
    full, tc = C.rank_queries(C.distmult_score_fn(emb, w), Q, batch=1024)
    save("b0_pubmedbert", full, tc)
