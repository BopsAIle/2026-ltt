"""Step 0: reload FL++ and KLaR checkpoints (3 encoders) and reproduce c4 / c2 full-filtered MRR on the
50k test subset (RandomState(42)). Pass = |delta| <= 0.002 against the stored json results.
Also checks rank_queries == fuselinker_plus.evaluate.full_ranks for FL++ (exact)."""
import json
import sys
import time

import numpy as np
import torch

sys.path.insert(0, "/home/anhlq/Documents/2026-ltt/case-study/primekg/scripts")
import cs1_common as C
from fuselinker_plus import evaluate as fev

kg = C.get_kg()
sub = kg.test_data[kg.test_sub_idx]
masks = fev.slice_masks(sub, kg.seen)
Q = C.make_queries(sub)
encs = sys.argv[1].split(",") if len(sys.argv) > 1 else C.ENCODERS
report = {}


def stored(path, rows_key=None):
    rows = json.load(open(path))
    rows = rows[rows_key] if rows_key else rows
    return {r["slice"]: r["MRR"] for r in rows if r["protocol"] == "full"}


def summarise(full):
    out = {}
    for s in ("c4_overall", "c2_one_seen", "c3_both_unseen"):
        m = np.concatenate([masks[s], masks[s]])
        out[s] = C.mrr(full[m])
    return out


for enc in encs:
    t0 = time.time()
    emb, w, meta = C.load_flpp(enc)
    full, tc = C.rank_queries(C.distmult_score_fn(emb, w), Q)
    ref_ranks = fev.full_ranks(emb, w, sub, kg.total_data, 1024, known=kg.known)
    max_diff = float(np.abs(ref_ranks - full).max())
    got = summarise(full)
    ref = stored(f"{C.FLPP_RUN.format(enc=enc)}/test_results.json")
    report[f"flpp_{enc}"] = {"got": got, "ref": {k: ref[k] for k in got}, "rank_vs_full_ranks_maxdiff": max_diff,
                             "meta": meta, "sec": round(time.time() - t0, 1)}
    np.savez(f"{C.RANKS}/step0_flpp_{enc}.npz", full=full, tc=tc)
    print(enc, "FL++", report[f"flpp_{enc}"], flush=True)
    del emb, w
    torch.cuda.empty_cache()

    t0 = time.time()
    k = C.KLaR(enc)
    full, tc = C.rank_queries(k.score_fn(), Q, batch=256)
    got = summarise(full)
    ref = stored(f"{C.KLAR_DIR}/output/primekg/results_primekg_{enc}.json", "test_rows")
    report[f"klar_{enc}"] = {"got": got, "ref": {kk: ref[kk] for kk in got}, "buffer_fix": k.buffer_fix,
                             "sec": round(time.time() - t0, 1)}
    torch.save(k.z_orig.cpu(), f"{C.CACHE}/klar_z_{enc}.pt")
    np.savez(f"{C.RANKS}/step0_klar_{enc}.npz", full=full, tc=tc)
    print(enc, "KLaR", report[f"klar_{enc}"], flush=True)
    del k
    torch.cuda.empty_cache()

ok = True
for key, v in report.items():
    for s in ("c4_overall", "c2_one_seen"):
        d = abs(v["got"][s] - v["ref"][s])
        v.setdefault("delta", {})[s] = d
        ok &= d <= 0.002
    if key.startswith("flpp"):
        ok &= v["rank_vs_full_ranks_maxdiff"] == 0.0
report["PASS"] = bool(ok)
prev = {}
try:
    prev = json.load(open(f"{C.OUT}/step0_reproduce.json"))
except FileNotFoundError:
    pass
prev.update(report)
prev["PASS"] = all(v.get("delta", {}).get(s, 0) <= 0.002 for k2, v in prev.items() if k2 != "PASS"
                   for s in ("c4_overall", "c2_one_seen"))
json.dump(prev, open(f"{C.OUT}/step0_reproduce.json", "w"), indent=1, default=float)
print("PASS" if ok else "FAIL", flush=True)
