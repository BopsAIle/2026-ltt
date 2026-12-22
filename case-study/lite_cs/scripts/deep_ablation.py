"""D2a — retraining ablations: which component of PrismLink-Lite earns the advantage?

Four variants retrained on Kegg50k with the identical budget and 3 seeds
(case-study/lite_cs/scripts/train_abl.sh):
  no1a      --stage1a_steps 0        : drop the Stage-1A InfoNCE text<->graph alignment
  nopair    --use_struct_pairwise 0  : drop the structural pairwise channels entirely
  norotate  --use_rotate 0           : drop the RotatE geometry branch
  noeid     --use_e_id 0             : drop the transductive id embedding (text/structure only)

All are read from the untyped rank dumps of their own test pass, so they sit on exactly the same
protocol as the main model, and are sliced to the two case-study relations.

usage: deep_ablation.py REL [REL ...]
"""
from __future__ import annotations

import os
import sys
from collections import defaultdict

import numpy as np

ROOT = "/home/anhlq/Documents/2026-ltt"
sys.path.insert(0, ROOT)
os.environ.setdefault("DGLBACKEND", "pytorch")
from fuselinker_plus import data as fdata  # noqa: E402

kg = fdata.load_kg("kegg50k")
te = np.asarray(kg.test_data, dtype=np.int64)
E = len(te)
rel2id = {kg.kg.index2relation[i][1]: i for i in range(kg.num_rels)}
RD = f"{ROOT}/prismlink_lite/out/ranks"

VAR = {
    "Lite (đầy đủ)": "_cs",
    "− Stage-1A InfoNCE": "_abl_no1a",
    "− kênh cấu trúc": "_abl_nopair",
    "− nhánh RotatE": "_abl_norotate",
    "− embedding id (chỉ text+cấu trúc)": "_abl_noeid",
}
RR: dict[str, np.ndarray] = {}
for name, tag in VAR.items():
    got = []
    for s in (42, 43, 44):
        p = f"{RD}/kegg50k__FuseLinkerV2_pubmedbert__s{s}{tag}.npz"
        if os.path.exists(p):
            r = np.load(p)["ranks"]
            if len(r) == 2 * E:
                got.append(1.0 / r)
    if got:
        RR[name] = (np.mean(got, 0), len(got))
    else:
        print(f"  (missing: {name})")

FULL = "Lite (đầy đủ)"


def ci(x, qn, mask, n=5000, seed=0):
    g = defaultdict(list)
    for i in np.where(mask)[0]:
        g[int(qn[i])].append(i)
    G = [np.array(v) for v in g.values()]
    rng = np.random.default_rng(seed)
    s = np.array([x[v].sum() for v in G])
    c = np.array([len(v) for v in G])
    idx = rng.integers(0, len(G), (n, len(G)))
    return tuple(np.percentile(s[idx].sum(1) / c[idx].sum(1), [2.5, 97.5]))


for rname in sys.argv[1:]:
    rid = rel2id[rname]
    em = te[:, 1] == rid
    print("\n" + "#" * 100)
    print(f"# {rname} — ablation ({int(em.sum())} test edges, untyped protocol)")
    print("#" * 100)
    for side, lab, qcol in ((1, "head -> tail", 0), (0, "tail -> head", 2)):
        sl = slice(side * E, (side + 1) * E)
        qn = te[:, qcol]
        print(f"\n== {lab}")
        print(f"   {'biến thể':<36}{'seed':>5}{'MRR':>9}{'H@1':>8}{'H@10':>8}   {'so với đầy đủ [CI95]':>28}")
        for name, (v, ns) in RR.items():
            x = v[sl][em]
            row = f"   {name:<36}{ns:>5}{x.mean():>9.4f}{np.mean(1/x <= 1):>8.3f}{np.mean(1/x <= 10):>8.3f}"
            if name != FULL:
                d = RR[FULL][0][sl] - v[sl]
                lo, hi = ci(d, qn, em)
                row += f"   {d[em].mean():>+9.4f} [{lo:+.4f},{hi:+.4f}]"
            print(row)
