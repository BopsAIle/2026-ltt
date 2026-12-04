"""Concrete examples: clean test queries where FL++ (all seeds) ranks the answer <= FL_MAX while every baseline
(KLaR median seed, Pop, PC, AA, text-kNN copy, text-cos) ranks it > BASE_MIN.
usage: examples.py DATASET "REL|side" [...]   side = head? / tail?
"""
import os, sys, json, re
import numpy as np, torch
ROOT = "/home/anhlq/Documents/2026-ltt"; HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT); os.environ.setdefault("DGLBACKEND", "pytorch")
from fuselinker_plus import data as fdata
from fuselinker_plus import evaluate as fev
ds = sys.argv[1]; wanted = sys.argv[2:]
FL_MAX = int(os.environ.get("FL_MAX", 10)); BASE_MIN = int(os.environ.get("BASE_MIN", 30)); TOPN = int(os.environ.get("TOPN", 15))
kg = fdata.load_kg(ds); N = kg.num_nodes; te = np.asarray(kg.test_data); tr = np.asarray(kg.train_data); E = len(te)
rel = [kg.kg.index2relation[i][1] for i in range(kg.num_rels)]
ENT = [str(kg.kg.index2entity[i]) for i in range(N)]
NAMEJ = json.load(open(f"{kg.data_dir}/fp_names_rich.json"))
nm = lambda i: (NAMEJ.get(ENT[i], {}).get("name") or ENT[i])
pf = lambda i: (NAMEJ.get(ENT[i], {}).get("profile") or "")
d = np.load(f"{HERE}/perquery_{ds}.npz")
fl, kl = d["rk_flpp"], d["rk_klar"]
base = {k: d[f"rk_{k}"][0] for k in ("pop", "pc", "aa", "textcos", "nncopy")}
clean = ~d["lexleak"] & ~d["pairleak"] & ~d["alias"]
tails, heads = fev._known_index(kg.total_data)
emb = None
p = f"{HERE}/ranks/{ds}__flpp_s42_emb.pt"
if os.path.exists(p):
    e = torch.load(p); emb, w = e["emb"].double().numpy(), e["w"].double().numpy()
gtext = {}
gp = f"{kg.data_dir}/fp_texts_rich_full.jsonl"
for side_lab in wanted:
    rname, sd = side_lab.split("|"); r = rel.index(rname.strip()); sd = 0 if sd.strip() == "head?" else 1
    m = (d["qrel"] == r) & (d["side"] == sd)
    ok = m & clean & (fl.max(0) <= FL_MAX) & (np.median(kl, 0) > BASE_MIN)
    for k, v in base.items(): ok &= v > BASE_MIN
    idx = np.where(ok)[0]
    idx = idx[np.argsort(fl.mean(0)[idx])][:TOPN]
    print(f"\n### {ds} {rname} {'(?, r, t)' if sd == 0 else '(h, r, ?)'}: {int(ok.sum())} qualifying of {int((m & clean).sum())} clean queries "
          f"(FL++ max-seed rank <= {FL_MAX}; KLaR median, Pop, PC, AA, textcos, nncopy all > {BASE_MIN})")
    for k in idx:
        q, a = int(d["qnode"][k]), int(d["anode"][k]); ti = k % E; h, rr, t = te[ti]
        top = ""
        if emb is not None:
            s = (emb[q] * w[r]) @ emb.T
            kn = heads.get((r, t), ()) if sd == 0 else tails.get((h, r), ())
            s[[x for x in kn if x != a]] = -np.inf
            tp = np.argsort(-s)[:3]; top = "; ".join(nm(int(x)) for x in tp)
        print(f"- Q={nm(q)} [{ENT[q]}, deg {d['qdeg'][k]}] -> A={nm(a)} [{ENT[a]}, deg {d['adeg'][k]}] | FL++ {'/'.join(str(int(x)) for x in fl[:, k])}"
              f" | KLaR {'/'.join(str(int(x)) for x in kl[:, k])} | Pop {base['pop'][k]:.0f} PC {base['pc'][k]:.0f} AA {base['aa'][k]:.0f}"
              f" nnTxt {base['nncopy'][k]:.0f} cos {base['textcos'][k]:.0f} | 2hop={int(d['path2'][k])} | FL++ top3: {top}")
