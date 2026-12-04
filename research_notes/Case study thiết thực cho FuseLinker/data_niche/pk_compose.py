"""PrimeKG c2 composition: which queries have an unseen query node and a seen answer."""
import sys, json, numpy as np
sys.path.insert(0, "/home/anhlq/Documents/2026-ltt/case-study/primekg/scripts")
import cs1_common as C
from fuselinker_plus import evaluate as fev
from collections import Counter
kg = C.get_kg()
q = np.load(f"{C.RANKS}/_queries.npz"); Q = q["Q"]; tidx = q["tidx"]
m = fev.slice_masks(kg.test_data, kg.seen)
c2 = m["c2_one_seen"][tidx]
qs, as_ = kg.seen[Q[:, 0]], kg.seen[Q[:, 2]]
sel = c2 & ~qs & as_
print("c2 queries", c2.sum(), "answer-seen (query unseen)", sel.sum(), "answer-unseen", (c2 & qs & ~as_).sum())
print("unique unseen query nodes", len(set(Q[sel, 0])))
print("query types", Counter(kg.types[i] for i in Q[sel, 0]).most_common())
print("rel x qtype", Counter((kg.rel_names[r], kg.types[qq], s) for qq, r, s in zip(Q[sel, 0], Q[sel, 1], Q[sel, 3])).most_common(40))
names = json.load(open(f"{kg.data_dir}/fp_names_rich.json"))
ud = [i for i in set(Q[sel, 0]) if kg.types[i] == "Drug"]
print("unseen drugs among queries", len(ud), "fields", Counter(f for i in ud for f in names[kg.ent[i]]["fields"]))
np.save("pk_c2_sel_idx.npy", np.where(sel)[0])
