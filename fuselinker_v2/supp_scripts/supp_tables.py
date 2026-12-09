"""Numbers for the supplementary tables rebuilt with FL++ v2 (and newest KLaR).
Prints: (1) v2 intermediate configs on KEGG50k, (2) slices on Hetionet/SuppKG, (4) degree by QUERY node,
(3) cumulative ablation, (5) ablation BERT/Flan-T5, (6) PrimeKG sampled — the last three once their runs exist.
"""
import json
import sys
from collections import defaultdict

import numpy as np

ROOT = "/home/anhlq/Documents/2026-ltt"
sys.path.insert(0, ROOT)
from fuselinker_plus import data as fdata  # noqa: E402

RES = f"{ROOT}/fuselinker_v2/results"
RANKS = f"{ROOT}/fuselinker_v2/out/ranks"
KR = f"{ROOT}/fuselinker_v2/out/klar_ranks"
KO = f"{ROOT}/klar/output_v2"
SEEDS = (42, 43, 44)


def recs(ds):
    out = []
    for l in open(f"{RES}/results_{ds}.jsonl"):
        out.append(json.loads(l))
    return out


def last_by(ds, tag, enc, seed):
    """Most recent record for (tag, enc, seed)."""
    r = [d for d in recs(ds) if d["tag"] == tag and d["encoder"] == enc and d["seed"] == seed]
    return r[-1] if r else None


def row(d, sl, key="test"):
    return next(x for x in d[key] if x["slice"] == sl)


def m(r):
    r = np.asarray(r, dtype=np.float64)
    return dict(MRR=(1 / r).mean(), H1=(r <= 1).mean(), H10=(r <= 10).mean(), MR=r.mean(), n=len(r))


def deg_groups(deg):
    return {"le2": deg <= 2, "3_10": (deg >= 3) & (deg <= 10), "gt10": deg > 10}


_KG = {}


def kg_of(ds):
    if ds not in _KG:
        _KG[ds] = fdata.load_kg(ds)
    return _KG[ds]


DEG_MODE = "answer"  # "answer": node to predict (as fuselinker_plus.evaluate.metrics_for and main-paper sec 7.6); "query"


def query_deg(ds, triples):
    """Degree used for stratification. ranks[0:E] = head queries (?, r, t), ranks[E:2E] = tail queries (h, r, ?)."""
    deg = kg_of(ds).train_degree
    if DEG_MODE == "query":
        return np.concatenate([deg[triples[:, 2]], deg[triples[:, 0]]])
    return np.concatenate([deg[triples[:, 0]], deg[triples[:, 2]]])


def fmt(x, d=3):
    return f"{x:.{d}f}".replace(".", ",")


def table1():
    print("\n### (1) v2 intermediate configs, KEGG50k PubMedBERT (query-node degree)")
    kg = kg_of("kegg50k")
    qd = query_deg("kegg50k", kg.test_data)
    G = deg_groups(qd)
    for tag, seeds in [("_v2_4stage", (42,)), ("_v2_oofpair", (42,)), ("_v2_ptype", (42,)), ("_v2_best", SEEDS)]:
        ms, gs = [], defaultdict(list)
        for sd in seeds:
            r = np.load(f"{RANKS}/kegg50k__FuseLinkerV2_pubmedbert__s{sd}{tag}.npz")["ranks"]
            ms.append(m(r))
            for g, msk in G.items():
                gs[g].append((1 / r[msk]).mean())
        mrr = [x["MRR"] for x in ms]
        print(tag, f"MRR {np.mean(mrr):.4f}±{np.std(mrr):.4f}", " ".join(f"{k} {np.mean([x[k] for x in ms]):.3f}" for k in ("H1", "H10", "MR")),
              "| deg", " ".join(f"{g} {np.mean(v):.3f}" for g, v in gs.items()), {g: int(msk.sum()) for g, msk in G.items()})
    # KLaR row
    out = []
    for sd in SEEDS:
        try:
            z = np.load(f"{KR}/kegg50k__klar_pubmedbert_s{sd}.npz")
        except FileNotFoundError:
            print("KLaR ranks missing")
            return
        r, t = z["ranks"], z["triples"]
        G2 = deg_groups(query_deg("kegg50k", t))
        out.append((m(r), {g: (1 / r[msk]).mean() for g, msk in G2.items()}))
    print("KLaR", f"MRR {np.mean([o[0]['MRR'] for o in out]):.4f}±{np.std([o[0]['MRR'] for o in out]):.4f}",
          " ".join(f"{k} {np.mean([o[0][k] for o in out]):.3f}" for k in ("H1", "H10", "MR")),
          "| deg", " ".join(f"{g} {np.mean([o[1][g] for o in out]):.3f}" for g in ("le2", "3_10", "gt10")))


def table2():
    print("\n### (2) slices, PubMedBERT 3 seeds")
    for ds, tag in [("hetionet_aligned", "_v2_rotres"), ("suppkg_v1", "_v2_rotres")]:
        kj = json.load(open(f"{KO}/{ds}/results_{ds}_pubmedbert.json"))
        for sl, ks in [("c1_train_seen", "c1"), ("c2_one_seen", "c2"), ("c3_both_unseen", "c3")]:
            v = [row(last_by(ds, tag, "pubmedbert", sd), sl) for sd in SEEDS]
            k = [p["slices"][ks] for p in kj["per_seed"]]
            print(ds, sl, "n", v[0]["n_queries"], "| KLaR", " ".join(f"{fmt(np.mean([x[a] for x in k]))}" for a in ("mrr", "hits1", "hits10")),
                  f"MR {np.mean([x['mr'] for x in k]):.0f}", "| v2", " ".join(f"{fmt(np.mean([x[a] for x in v]))}" for a in ("MRR", "H@1", "H@10")),
                  f"MR {np.mean([x['MR'] for x in v]):.0f}")


def table4():
    print("\n### (4) degree by QUERY node, PubMedBERT 3 seeds (MRR H1 H10 MR)")
    for ds, tag in [("kegg50k", "_v2_best"), ("hetionet_aligned", "_v2_rotres"), ("suppkg_v1", "_v2_rotres")]:
        kg = kg_of(ds)
        G = deg_groups(query_deg(ds, kg.test_data))
        v2 = {g: [] for g in G}
        for sd in SEEDS:
            r = np.load(f"{RANKS}/{ds}__FuseLinkerV2_pubmedbert__s{sd}{tag}.npz")["ranks"]
            for g, msk in G.items():
                v2[g].append(m(r[msk]))
        kl = {g: [] for g in G}
        ok = True
        for sd in SEEDS:
            try:
                z = np.load(f"{KR}/{ds}__klar_pubmedbert_s{sd}.npz")
            except FileNotFoundError:
                ok = False
                break
            G2 = deg_groups(query_deg(ds, z["triples"]))
            for g, msk in G2.items():
                kl[g].append(m(z["ranks"][msk]))
        for g in G:
            a = " ".join(f"{np.mean([x[k] for x in v2[g]]):.4f}" for k in ("MRR", "H1", "H10", "MR"))
            b = " ".join(f"{np.mean([x[k] for x in kl[g]]):.4f}" for k in ("MRR", "H1", "H10", "MR")) if ok else "-"
            print(ds, g, "n", int(G[g].sum()), "| KLaR", b, "| v2", a)


def table3():
    print("\n### (3) cumulative, PubMedBERT s42 (c2, c4)")
    for ds in ("suppkg_v1", "hetionet_aligned", "kegg50k"):
        for i in range(7):
            d = last_by(ds, f"_incr{i}", "pubmedbert", 42)
            if d is None:
                continue
            print(ds, i, "c4", fmt(row(d, "c4_overall")["MRR"]), "c2", fmt(row(d, "c2_one_seen")["MRR"]) if row(d, "c2_one_seen")["n_queries"] else "-", d["best_stage"])


ABL = ["_abl_no_pairwise", "_abl_no_eid", "_abl_no_rotate", "_abl_no_oof", "_abl_no_cold", "_abl_no_1a",
       "_abl_unfreeze", "_abl_minmax", "_abl_no_1b"]


def table5():
    print("\n### (5) ablation BERT / Flan-T5 (3 seeds): KEGG c4 | Het c4 | Het c2")
    base = {"kegg50k": "_v2_best", "hetionet_aligned": "_v2_rotres"}
    for tag in ["FULL"] + ABL:
        cells = []
        for enc in ("bert", "flant5"):
            for ds, sl in [("kegg50k", "c4_overall"), ("hetionet_aligned", "c4_overall"), ("hetionet_aligned", "c2_one_seen")]:
                t = base[ds] if tag == "FULL" else tag
                v = [last_by(ds, t, enc, sd) for sd in SEEDS]
                v = [row(x, sl)["MRR"] for x in v if x is not None]
                cells.append(f"{np.mean(v):.4f}({len(v)})" if v else "-")
        print(tag, " | ".join(cells))


def table6():
    print("\n### (6) PrimeKG sampled-100, seed 42 (c4 MRR, H@10, c2, c3) + full c4")
    kj = json.load(open(f"{KO}/primekg/results_primekg_all.json"))
    for enc in ("pubmedbert", "bert", "flant5"):
        rows = kj[enc]
        s = {r["slice"]: r for r in rows if r.get("protocol") == "sampled"}
        print(enc, "KLaR", fmt(s["c4_overall"]["MRR"]), fmt(s["c4_overall"]["H@10"]), fmt(s["c2_one_seen"]["MRR"]), fmt(s["c3_both_unseen"]["MRR"]))
        d = last_by("primekg", "_b1200_v2s", enc, 42)
        if d is None or not d.get("sampled_test"):
            print(enc, "v2 sampled missing")
            continue
        s = {r["slice"]: r for r in d["sampled_test"]}
        print(enc, "v2  ", fmt(s["c4_overall"]["MRR"]), fmt(s["c4_overall"]["H@10"]), fmt(s["c2_one_seen"]["MRR"]), fmt(s["c3_both_unseen"]["MRR"]),
              "| full c4", fmt(row(d, "c4_overall")["MRR"], 4))


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "124356"
    if len(sys.argv) > 2:
        DEG_MODE = sys.argv[2]
    for ch in which:
        {"1": table1, "2": table2, "3": table3, "4": table4, "5": table5, "6": table6}[ch]()
