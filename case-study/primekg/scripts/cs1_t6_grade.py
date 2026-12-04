"""Manual grading of out/T6_evidence_raw.csv -> out/T6_evidence.csv (tiers + outcome + leak flags).
Tier scale: T0 approved/label | T1 phase 3-4 trial | T2 phase 2 | T3 phase 1 / observational | T4 curated mechanism
(CTD marker/mechanism) | T5 plausible only (phenotype / class reasoning, no direct source) | T6 nothing found.
Grades were assigned by reading the CTD rows and every matched NCT record (see notes)."""
import pandas as pd

OUT = "/home/anhlq/Documents/2026-ltt/case-study/primekg/out"
raw = pd.read_csv(f"{OUT}/T6_evidence_raw.csv")
G = {
    ("Racecadotril", "diarrheal disease"): ("T0", "POS",
        "Approved antisecretory for acute diarrhoea (EU); CTD therapeutic (PMID 1624154, 3481337, 3519939); efficacy "
        "trials NCT03463512 & NCT03473561 (Ph3, results), NCT01153854 (Ph3), NCT01577043 (Ph4), NCT07392931, NCT05216822, "
        "NCT06529497, NCT04885049. Excluded: NCT01302093/NCT01476683 (PK/bioequivalence), NCT03005821 (massage trial, drug "
        "not the intervention). = parent of the held-out answer 'acute diarrhea' and the drug profile text says 'treatment "
        "of Diarrhea, Acute Diarrhea' -> rediscovery of a text-given label, not a discovery."),
    ("Racecadotril", "constipation disorder"): ("T5", "NEG/HARM",
        "Constipation is a known adverse effect of an antisecretory antidiarrhoeal; as an *indication* it is the opposite "
        "of the drug's action. Wrong direction (same organ system)."),
    ("Racecadotril", "peptic ulcer disease"): ("T6", "—", "CTD only gene-inferred 'Peptic Ulcer Hemorrhage' via AGT (not evidence)."),
    ("Clobutinol", "sudden cardiac arrest"): ("T4", "HARM (đúng hướng chống chỉ định)",
        "CTD marker/mechanism Clobutinol–'Arrhythmias, Cardiac' (PMID 19034038) + KCNH2(hERG)-inferred Long QT / Torsades. "
        "Withdrawn 2007 for QT prolongation; QT→TdP→sudden cardiac arrest is the mechanistic chain. But the drug profile "
        "text itself says 'may prolong the QT interval … cause cardiac arrhythmia' -> answer-in-text."),
    ("Sebelipase alfa", "hypoalphalipoproteinemia"): ("T5", "—",
        "Low HDL is part of the LAL-D lipid phenotype; plausible only as a phenotype of the true indication, no source "
        "for it as a separate indication."),
    ("Sebelipase alfa", "hyperlipidemia, familial combined, LPL related"): ("T5", "—",
        "LAL-D can mimic familial combined hyperlipidaemia (differential diagnosis); no trial/CTD for this indication."),
}
DEFAULT_NOTE = {
    "Sebelipase alfa": "No CTD row, no CT.gov trial (all 9 Sebelipase trials are LAL-D). Lipoprotein-lipase / chylomicron "
                       "disorders involve a different enzyme (LPL, not LAL): lexical-semantic neighbour of 'lipase', not a mechanism.",
    "Racecadotril": "No CTD direct row, no CT.gov trial among the drug's 15 studies (all diarrhoea or PK). GI-tract neighbour of the true indication.",
    "Clobutinol": "No CTD row, 1 CT.gov study (unrelated). The disease is a frequent contraindication hub in PrimeKG (same list as Popularity).",
}
rows = []
for _, x in raw.iterrows():
    tier, outc, note = G.get((x.drug, x.candidate), ("T6", "—", DEFAULT_NOTE[x.drug]))
    rows.append({**x.to_dict(), "tier": tier, "outcome": outc, "note": note,
                 "leak: pair in PrimeKG": "có" if isinstance(x["pair in PrimeKG (other rel)"], str) else "không",
                 "leak: nguồn là CTD/DrugBank (upstream PrimeKG)": "có" if tier in ("T0", "T4") else "—"})
pd.DataFrame(rows).to_csv(f"{OUT}/T6_evidence.csv", index=False)
print(pd.DataFrame(rows).groupby(["drug", "tier"]).size())
