"""Step 2: Part A -- the 19 held-out TREATS/PREVENTS -> Alzheimer's Disease test triples,
plus top-k / nearest-neighbour views for the cold-start heads colostrinin (test) and Galanthus nivalis (valid).

Outputs (out/):
  tableA.tsv               one row per test triple: ranks under FL++/KLaR/Pop (seed 42 + median of 3 seeds),
                           both query directions, type-filtered rank, provenance, annotation label
  topk_<name>.tsv          top-10 tails of (head, TREATS, ?) per model (seed 42), unfiltered and Disease-filtered
  nn_colostrinin.tsv       5 nearest nodes to colostrinin in the PubMedBERT name space and in FL++ final space
  crosscheck_tableA.json   adapter rank vs full_ranks array (must be identical)
"""
from __future__ import annotations

import csv
import json

import numpy as np

from adapters import make
from cs_common import (ANN_DIR, DATA_DIR, MODEL_LABEL, OUT_DIR, SEEDS, get_kg, load_ranks, provenance,
                       rank_of, test_index, topk, write_tsv)

AD = "C0002395"
COLD = {"colostrinin": ("C0538802", "TREATS"), "galanthus": ("DC0331658", "TREATS")}
DISEASE_TYPES = ("Disease or Syndrome",)
K = 10


def main():
    kg = get_kg()
    ad = kg.e2i[AD]
    rels = [kg.r2i["TREATS"], kg.r2i["PREVENTS"]]
    trip = [tuple(x) for x in kg.test.tolist() if x[2] == ad and x[1] in rels]
    assert len(trip) == 19, len(trip)
    dis_mask = kg.type_mask(DISEASE_TYPES)
    ann = {r["head_cui"]: r for r in csv.DictReader(open(f"{ANN_DIR}/heads_A.tsv"), delimiter="\t")}
    prov = provenance({(kg.cui(h), kg.i2r[r], kg.cui(t)) for h, r, t in trip})

    # cold-start query triples: (head, TREATS, AD) where the AD edge is held out (test or valid)
    cold = {k: (kg.e2i[c], kg.r2i[r], ad) for k, (c, r) in COLD.items()}

    res = {}            # (model, seed) -> {"tail": {triple: rank}, "head": ..., "tail_dis": ...}
    tops, crosscheck = {}, {}
    for model in ("flplus", "klar", "pop"):
        for seed in (SEEDS if model != "pop" else (42,)):
            A = make(model, seed)
            d = {"tail": {}, "head": {}, "tail_dis": {}}
            for (h, r, t) in trip + list(cold.values()):
                st = A.score_tails(h, r)
                kn_t = kg.known_for("tail", h=h, r=r)
                d["tail"][(h, r, t)] = rank_of(st, t, kn_t)
                d["tail_dis"][(h, r, t)] = rank_of(st, t, kn_t, cand_mask=dis_mask)
                d["head"][(h, r, t)] = rank_of(A.score_heads(r, t), h, kg.known_for("head", r=r, t=t))
            # cross-check against the full-rank arrays of s0 (head queries first, then tail queries)
            full = load_ranks(model, seed)
            E = len(kg.test)
            bad = []
            for tr in trip:
                i = test_index(kg, *tr)
                if abs(full[E + i] - d["tail"][tr]) > 1e-6 or abs(full[i] - d["head"][tr]) > 1e-6:
                    bad.append([kg.cui(tr[0]), full[E + i], d["tail"][tr], full[i], d["head"][tr]])
            crosscheck[f"{model}_seed{seed}"] = {"n_checked": 2 * len(trip), "mismatches": bad}
            res[(model, seed)] = d
            if seed == 42:
                for key, (h, r, t) in cold.items():
                    st = A.score_tails(h, r)
                    kn = kg.known_for("tail", h=h, r=r) - {t}      # keep the held-out answer visible
                    tops[(key, model, "all")] = topk(st, K, kn)
                    tops[(key, model, "disease")] = topk(st, K, kn, cand_mask=dis_mask)
                if model == "flplus":
                    flemb = A.emb.float().cpu().numpy()
            del A

    # ---------------------------------------------------------------- tableA.tsv
    def med(model, kind, tr):
        seeds = SEEDS if model != "pop" else (42,)
        return float(np.median([res[(model, s)][kind][tr] for s in seeds]))

    rows = []
    for tr in sorted(trip, key=lambda x: (kg.train_degree[x[0]], kg.name(x[0]))):
        h, r, t = tr
        cui = kg.cui(h)
        pv = sorted(prov.get((cui, kg.i2r[r], AD), []), key=lambda p: -p["conf"])
        pv_test = [p for p in pv if p["split"] == "test"] or pv
        a = ann.get(cui, {})
        row = {"head_cui": cui, "head_name": kg.name(h), "relation": kg.i2r[r], "train_deg": int(kg.train_degree[h]),
               "label": a.get("label", ""), "what_it_is": a.get("what_it_really_is", "")}
        for m in ("flplus", "klar", "pop"):
            row[f"{m}_tail_s42"] = res[(m, 42)]["tail"][tr]
            row[f"{m}_tail_med"] = med(m, "tail", tr)
            row[f"{m}_tail_dis_s42"] = res[(m, 42)]["tail_dis"][tr]
            row[f"{m}_head_s42"] = res[(m, 42)]["head"][tr]
        row["n_mentions"] = len(pv)
        row["pmid"] = pv_test[0]["pmid"] if pv_test else ""
        row["conf"] = round(pv_test[0]["conf"], 3) if pv_test else ""
        row["sentence"] = pv_test[0]["sentence"] if pv_test else ""
        rows.append(row)
    cols = list(rows[0])
    write_tsv(f"{OUT_DIR}/tableA.tsv", rows, cols)

    # cold-start rows (colostrinin from test, Galanthus from valid)
    cold_rows = []
    for key, tr in cold.items():
        row = {"query": key, "head_cui": kg.cui(tr[0]), "head_name": kg.name(tr[0]),
               "train_deg": int(kg.train_degree[tr[0]]), "split_of_AD_edge": kg.split_of(*tr)}
        for m in ("flplus", "klar", "pop"):
            row[f"{m}_tail_s42"] = res[(m, 42)]["tail"][tr]
            row[f"{m}_tail_med"] = med(m, "tail", tr)
            row[f"{m}_tail_dis_s42"] = res[(m, 42)]["tail_dis"][tr]
            row[f"{m}_head_s42"] = res[(m, 42)]["head"][tr]
        cold_rows.append(row)
    write_tsv(f"{OUT_DIR}/cold_start_AD.tsv", cold_rows, list(cold_rows[0]))

    # ---------------------------------------------------------------- top-k tables
    for key in cold:
        out = []
        for m in ("flplus", "klar", "pop"):
            for view in ("all", "disease"):
                for rank, (i, s) in enumerate(tops[(key, m, view)], 1):
                    out.append({"model": MODEL_LABEL[m], "view": view, "rank": rank, "cui": kg.cui(i),
                                "name": kg.name(i), "type": kg.type_str(i), "train_deg": int(kg.train_degree[i]),
                                "is_heldout_answer": kg.cui(i) == AD, "score": round(s, 4)})
        write_tsv(f"{OUT_DIR}/topk_{key}.tsv", out, list(out[0]))

    # ---------------------------------------------------------------- nearest neighbours of colostrinin
    c = kg.e2i["C0538802"]
    name_emb = np.load(f"{DATA_DIR}/fp_name_rich_pubmedbert_768.npy").astype(np.float32)
    nn_rows = []
    for space, X in (("pubmedbert_name", name_emb), ("flplus_final_emb_seed42", flemb)):
        Xn = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)
        sim = Xn @ Xn[c]
        sim[c] = -np.inf
        for rank, i in enumerate(np.argsort(-sim)[:5], 1):
            nn_rows.append({"space": space, "rank": rank, "cui": kg.cui(i), "name": kg.name(i),
                            "type": kg.type_str(i), "train_deg": int(kg.train_degree[i]),
                            "cosine": round(float(sim[i]), 4),
                            "has_TREATS_AD_in_train": bool(i in kg.heads.get((kg.r2i["TREATS"], ad), set())
                                                            and kg.split_of(i, kg.r2i["TREATS"], ad) == "train")})
    write_tsv(f"{OUT_DIR}/nn_colostrinin.tsv", nn_rows, list(nn_rows[0]))

    json.dump(crosscheck, open(f"{OUT_DIR}/crosscheck_tableA.json", "w"), indent=1)
    n_bad = sum(len(v["mismatches"]) for v in crosscheck.values())
    print(f"crosscheck mismatches: {n_bad}")
    print("cold-start:")
    for r in cold_rows:
        print(" ", {k: r[k] for k in r if k.endswith("s42") or k in ("query", "split_of_AD_edge")})


if __name__ == "__main__":
    main()
