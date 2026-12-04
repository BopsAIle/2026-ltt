"""Rank PrimeKG c2 answer-seen queries with FL++ embeddings computed from stripped drug profiles."""
import sys, os, json, numpy as np, torch
sys.path.insert(0, "/home/anhlq/Documents/2026-ltt/case-study/primekg/scripts")
import cs1_common as C
OUT = os.path.dirname(os.path.abspath(__file__)); tag = sys.argv[1]
kg = C.get_kg(); Q = np.load(f"{C.RANKS}/_queries.npz")["Q"]; sel = np.load(f"{OUT}/pk_c2_sel_idx.npy")
d = torch.load(f"{OUT}/emb_primekg_{tag}.pt"); ref = torch.load(f"{C.CACHE}/flpp_pubmedbert.pt")
tgt = json.load(open(f"{OUT}/pk_strip_profiles.json"))["targets"]
diff = (d["emb"] - ref["emb"]).abs().max(1).values.numpy()
m = np.ones(len(diff), bool); m[tgt] = False
print(tag, "max |d emb| on untouched nodes %.2e, on stripped nodes median %.3f; w equal %s" % (diff[m].max(), np.median(diff[tgt]), torch.equal(d["w"], ref["w"])))
full, tc = C.rank_queries(C.distmult_score_fn(d["emb"].to(C.DEV), d["w"].to(C.DEV)), Q[sel], batch=512)
orig = np.load(f"{C.RANKS}/flpp_pubmedbert.npz")
print("MRR full %.4f (orig %.4f)  tc %.4f (orig %.4f)" % (C.mrr(full), C.mrr(orig["full"][sel]), C.mrr(tc), C.mrr(orig["tc"][sel])))
np.savez(f"{OUT}/pk_c2_flpp_{tag}.npz", full=full, tc=tc)
