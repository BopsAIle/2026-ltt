"""Step 3 (appendix): top-10 INTERACTS_WITH partners for St John's wort and ginkgo, per model (seed 42).
INTERACTS_WITH is stored once per unordered pair, so known partners are filtered in BOTH directions and
both query directions are merged (score of a candidate = max of tail-query and head-query score is NOT used:
DistMult/pop are symmetric anyway; for KLaR we use the tail query (herb, r, ?)).
Also reports the filtered rank of warfarin / warfarin sodium in each list.
Outputs out/partB_topk.tsv, out/partB_warfarin.tsv
"""
from __future__ import annotations

from adapters import make
from cs_common import MODEL_LABEL, OUT_DIR, get_kg, rank_of, topk, write_tsv

HERBS = {"st_johns_wort": "DC0813171", "ginkgo_leaf": "DC0872895"}
ALIASES = {  # other nodes in the KG that denote the same herb (never counted as a 'prediction')
    "st_johns_wort": ["C0936242"],                             # Goat weed
    "ginkgo_leaf": ["DC0330206", "C0599524"],                  # Arbre aux quarante ecus (= Ginkgo biloba), Ginkgolides
}
TARGETS = {"warfarin": "C0043031", "warfarin_sodium": "C0376218"}
K = 10


def main():
    kg = get_kg()
    r = kg.r2i["INTERACTS_WITH"]
    out, wf = [], []
    for m in ("flplus", "klar", "pop"):
        A = make(m, 42)
        for key, cui in HERBS.items():
            h = kg.e2i[cui]
            s = A.score_tails(h, r)
            kn = kg.known_for("tail", h=h, r=r, symmetric=True)
            excl = [h] + [kg.e2i[a] for a in ALIASES[key]]
            for rank, (i, sc) in enumerate(topk(s, K, kn, exclude=excl), 1):
                out.append({"herb": key, "model": MODEL_LABEL[m], "rank": rank, "cui": kg.cui(i), "name": kg.name(i),
                            "type": kg.type_str(i), "train_deg": int(kg.train_degree[i]), "score": round(sc, 4)})
            for tname, tcui in TARGETS.items():
                t = kg.e2i[tcui]
                wf.append({"herb": key, "model": MODEL_LABEL[m], "target": tname,
                           "filtered_rank": rank_of(s, t, set(kn) | set(excl)),
                           "already_known_pair": t in kn})
        del A
    write_tsv(f"{OUT_DIR}/partB_topk.tsv", out, list(out[0]))
    write_tsv(f"{OUT_DIR}/partB_warfarin.tsv", wf, list(wf[0]))
    known_rows = []
    for key, cui in HERBS.items():
        h = kg.e2i[cui]
        for i in sorted(kg.known_for("tail", h=h, r=r, symmetric=True)):
            pair = [(h, r, i), (i, r, h)]
            sp = next((kg.split_of(*p) for p in pair if kg.split_of(*p)), None)
            known_rows.append({"herb": key, "partner_cui": kg.cui(i), "partner": kg.name(i), "split": sp})
    write_tsv(f"{OUT_DIR}/partB_known_partners.tsv", known_rows, list(known_rows[0]))
    for row in wf:
        print(row)


if __name__ == "__main__":
    main()
