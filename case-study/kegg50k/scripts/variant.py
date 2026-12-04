"""Paths for the two variants of case study #3 (select with env CS_VARIANT=orig|all, default orig).

orig : models / graph = Kegg50k TRAIN split only (A1-A4 as run on 2026-12-02..04; never overwritten).
all  : models / graph = Kegg50k train+valid+test (user decision 2026-12-04). Retrained FL++ in
       runs_all/flpp_seed*, KLaR in runs_all/klar/, data in data_all/kegg50k_all and klar_all/pro_data.
"""
import os

ROOT = "/home/anhlq/Documents/2026-ltt"
CS = f"{ROOT}/case-study/kegg50k"
VARIANT = os.environ.get("CS_VARIANT", "orig")
assert VARIANT in ("orig", "all", "cur"), VARIANT
# cur : reference only = FL++ retrained with the CURRENT fuselinker_plus code on the train split
#       (code changed on 2026-11-28 after the benchmark checkpoints); KLaR as in orig.

if VARIANT in ("orig", "cur"):
    KG = "kegg50k"
    EMB = f"{CS}/emb"
    KLAR_PRO = f"{ROOT}/klar/data/kegg50k/pro_data"
    KLAR_CKPT = f"{ROOT}/klar/output/KLaR_pubmedbert_E64_K4_seed{{sd}}/best_model.pt"
    OUT_A3 = f"{CS}/out"
    OUT_A4 = f"{CS}/out_A4"
else:
    KG = f"{CS}/data_all/kegg50k_all"
    EMB = f"{CS}/emb_all"
    KLAR_PRO = f"{CS}/klar_all/pro_data"
    KLAR_CKPT = f"{CS}/runs_all/klar/KLaR_pubmedbert_E64_K4_seed{{sd}}/best_model.pt"
    OUT_A3 = f"{CS}/out_all"
    OUT_A4 = f"{CS}/out_all_A4"

FLPP_RUNS = {"orig": f"{ROOT}/fuselinker_plus/runs/kegg50k/best_pubmedbert_rich/seed{{sd}}_full1vsall",
             "all": f"{CS}/runs_all/flpp_seed{{sd}}",
             "cur": f"{CS}/runs_trainonly_cur/flpp_seed{{sd}}"}[VARIANT]
if VARIANT == "cur":
    EMB, OUT_A3, OUT_A4 = f"{CS}/emb_cur", f"{CS}/out_cur", f"{CS}/out_cur_A4"
