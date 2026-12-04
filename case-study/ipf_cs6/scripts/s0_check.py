"""S0: (1) recompute FL++ head-side ranks (query = disease, answer = drug) for the test edges of the
drug->disease relation from the dumped embeddings and compare with the stored rank files;
(2) list per-model MRR on that slice from the stored rank files (an existing-data first look, no new key).
usage: s0_check.py  -> out/s0_check.md"""
import os, sys
import numpy as np, torch
ROOT = "/home/anhlq/Documents/2026-ltt"
sys.path.insert(0, ROOT); os.environ.setdefault("DGLBACKEND", "pytorch")
from fuselinker_plus import data as fdata
from fuselinker_plus import evaluate as fev
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = f"{HERE}/../out"
CB = f"{ROOT}/case-study/caseB"
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
REL = {"hetionet_aligned": "CtD", "kegg50k": "DRUG_EFFICACY_DISEASE"}
lines = ["# S0 — kiểm tra tái lập\n"]
for ds, rname in REL.items():
    kg = fdata.load_kg(ds)
    te = np.asarray(kg.test_data); E = len(te)
    rel = [kg.kg.index2relation[i][1] for i in range(kg.num_rels)]
    r = rel.index(rname); m = te[:, 1] == r; idx = np.where(m)[0]
    tails, heads = fev._known_index(kg.total_data)
    lines.append(f"## {ds} — {rname}: {m.sum()} test edges (head-side = query disease → drug)\n")
    for sd in (42, 43, 44):
        d = torch.load(f"{CB}/emb/{ds}__flpp_s{sd}_emb.pt", map_location=DEV)
        emb, w = d["emb"].to(DEV), d["w"].to(DEV)
        b = torch.as_tensor(te[idx], device=DEV)
        sc = ((emb[b[:, 2]] * w[b[:, 1]]) @ emb.t()).double()
        ar = torch.arange(len(idx), device=DEV); tgt = sc[ar, b[:, 0]].clone()
        for i, (h, rr, t) in enumerate(te[idx].tolist()):
            kn = [k for k in heads[(rr, t)] if k != h]
            if kn: sc[i, kn] = float("-inf")
        sc[ar, b[:, 0]] = tgt
        mine = (1 + (sc > tgt[:, None]).sum(1) + 0.5 * ((sc == tgt[:, None]).sum(1) - 1)).cpu().numpy()
        stored = np.load(f"{CB}/ranks/{ds}__flpp_s{sd}.npz")["ranks"][idx]
        lines.append(f"- FL++ s{sd}: max|Δrank| = {np.abs(mine - stored).max():.3g}, MRR mine {np.mean(1/mine):.4f} vs stored {np.mean(1/stored):.4f}")
    lines.append("\n| model | MRR (head-side) | H@10 | MRR (tail-side, drug→disease) |\n|---|---|---|---|")
    for f in sorted(os.listdir(f"{CB}/ranks")):
        if not f.startswith(ds + "__"): continue
        rk = np.load(f"{CB}/ranks/{f}")["ranks"]
        h, t = rk[:E][idx], rk[E:][idx]
        lines.append(f"| {f[len(ds)+2:-4]} | {np.mean(1/h):.4f} | {np.mean(h <= 10):.3f} | {np.mean(1/t):.4f} |")
    lines.append("")
open(f"{OUT}/s0_check.md", "w").write("\n".join(lines))
print("\n".join(lines))
