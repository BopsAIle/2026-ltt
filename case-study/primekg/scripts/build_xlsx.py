"""Collect out/T*.csv into out/case_study_1_primekg.xlsx (one sheet per table). Needs pandas + openpyxl."""
import os
import sys

import pandas as pd

OUT = "/home/anhlq/Documents/2026-ltt/case-study/primekg/out"
SHEETS = [("T1_MRR_full", "T1_mrr_full.csv"), ("T1_MRR_typeconstr", "T1_mrr_tc.csv"), ("T1_long", "T1_long.csv"),
          ("T1_by_relation", "T1_by_relation.csv"), ("T1_bootstrap", "T1_bootstrap.csv"),
          ("T2_drug_disease", "T2_drug_disease.csv"), ("T3_top10", "T3_top10.csv"),
          ("T4_jaccard_summary", "T4_jaccard_summary.csv"), ("T4_jaccard_12", "T4_jaccard_12.csv"),
          ("T5_name_neighbours", "T5_name_neighbours.csv"), ("T6_evidence", "T6_evidence.csv"),
          ("T6_trials", "T6_trials.csv"), ("fig_mrr_by_degree", "fig_mrr_by_degree.csv"), ("step0", "step0.csv")]
with pd.ExcelWriter(f"{OUT}/case_study_1_primekg.xlsx") as xw:
    for sheet, f in SHEETS:
        if os.path.exists(f"{OUT}/{f}"):
            pd.read_csv(f"{OUT}/{f}").to_excel(xw, sheet_name=sheet, index=False)
            for col in xw.sheets[sheet].columns:
                xw.sheets[sheet].column_dimensions[col[0].column_letter].width = min(
                    60, max(10, max(len(str(c.value or "")) for c in col[:200]) + 2))
print("xlsx written")
