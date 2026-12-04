"""S0b: paired bootstrap on the existing test edges of the drug->disease relation, head-side
(query disease -> drug). FL++ = mean reciprocal rank over 3 seeds; both untyped (flpp) and slot-typed
(flppslot, same candidate protocol as the struct baselines). Bootstrap over test edges, 10k resamples."""
import os, sys, numpy as np
sys.path.insert(0, "/home/anhlq/Documents/2026-ltt"); os.environ.setdefault("DGLBACKEND", "pytorch")
from fuselinker_plus import data as fdata
CB = "/home/anhlq/Documents/2026-ltt/case-study/caseB/ranks"
REL = {"hetionet_aligned": "CtD", "kegg50k": "DRUG_EFFICACY_DISEASE"}
rng = np.random.default_rng(0); out = ["# S0b — Δ ghép cặp trên cạnh test sẵn có (bệnh → thuốc)\n"]
for ds, rn in REL.items():
    kg = fdata.load_kg(ds); te = np.asarray(kg.test_data); E = len(te)
    r = [kg.kg.index2relation[i][1] for i in range(kg.num_rels)].index(rn); idx = np.where(te[:, 1] == r)[0]
    rr = lambda f: 1 / np.load(f"{CB}/{ds}__{f}.npz")["ranks"][:E][idx]
    fl = {k: np.mean([rr(f"{k}_s{s}") for s in (42, 43, 44)], 0) for k in ("flpp", "flppslot")}
    seeds = {k: [rr(f"{k}_s{s}") for s in (42, 43, 44)] for k in ("flpp", "flppslot")}
    out.append(f"## {ds} {rn} (n={len(idx)})\n\n| FL++ | baseline | MRR FL++ | MRR base | Δ | 95% CI | Δ seed tệ nhất |\n|---|---|---|---|---|---|---|")
    B = rng.integers(0, len(idx), (10000, len(idx)))
    for k in ("flpp", "flppslot"):
        for b in ("struct_aa", "struct_pc", "struct_ppr", "struct_pprrw", "struct_nncopy", "pop"):
            base = rr(b); d = fl[k] - base; bs = d[B].mean(1)
            worst = min((s - base).mean() for s in seeds[k])
            out.append(f"| {k} | {b[7:] if b.startswith('struct_') else b} | {fl[k].mean():.4f} | {base.mean():.4f} | {d.mean():+.4f} | [{np.quantile(bs,.025):+.4f}, {np.quantile(bs,.975):+.4f}] | {worst:+.4f} |")
    out.append("")
open("out/s0b_paired.md", "w").write("\n".join(out)); print("\n".join(out))
