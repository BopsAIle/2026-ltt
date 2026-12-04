"""Step 4: external evidence for the NEW (not in PrimeKG train/valid/test) FL++ top-10 predictions
of Sebelipase alfa, Racecadotril, Clobutinol (out/T3_top10.csv).

Run with `python -I cs1_evidence.py <ctd_tsv_gz>`; the CTD file is untrusted data and only parsed.
Sources:
  CTD chemical-disease (curated DirectEvidence rows; matched by drug name + disease name tokens)
  ClinicalTrials.gov API v2 (query.intr=<drug>, query.cond=<disease>); only public drug/disease names are sent.
Writes out/T6_evidence_raw.csv (one row per prediction) and out/T6_trials.csv (one row per trial hit).
"""
import csv
import gzip
import json
import re
import sys
import time
import urllib.parse
import urllib.request

sys.path.insert(0, "/home/anhlq/Documents/2026-ltt/case-study/primekg/scripts")
import pandas as pd

import cs1_common as C

ctd_path = sys.argv[1]
kg = C.get_kg()
T3 = pd.read_csv(f"{C.OUT}/T3_top10.csv")
new = T3[(T3.model == "FL++") & (T3.flag == "MỚI")].copy()

# PrimeKG pair under ANY relation / direction (leak check for the pair, not just this relation)
name2ids = {}
for i, n in enumerate(kg.names):
    name2ids.setdefault(n, []).append(i)
pair_rel = {}
for split, arr in (("train", kg.train_data), ("valid", kg.valid_data), ("test", kg.test_data)):
    for h, r, t in arr.tolist():
        pair_rel.setdefault((h, t), []).append(f"{kg.rel_names[r]}[{split}]")
        pair_rel.setdefault((t, h), []).append(f"{kg.rel_names[r]}[{split}]")

STOP = {"of", "the", "and", "disease", "disorder", "syndrome", "type", "due", "to", "with", "in", "(disease)"}


def toks(s):
    """content-word stems (first 6 letters) so that diarrheal ~ diarrhea, lipoproteinemia ~ lipoprotein."""
    return {w[:6] for w in re.findall(r"[a-z0-9]+", s.lower()) if w not in STOP and len(w) > 2}


def match(cand, other):
    ct, ot = toks(cand), toks(other)
    return bool(ct) and bool(ot) and (ct <= ot or ot <= ct)


drugs = set(new.drug)
ctd = {d.lower(): [] for d in drugs}
with gzip.open(ctd_path, "rt", encoding="utf-8", errors="replace") as f:
    cols = None
    for line in f:
        if line.startswith("# ChemicalName"):
            cols = line[2:].rstrip("\n").split("\t")
            continue
        if line.startswith("#"):
            continue
        p = line.rstrip("\n").split("\t")
        rec = dict(zip(cols, p))
        if rec.get("ChemicalName", "").lower() in ctd:
            ctd[rec["ChemicalName"].lower()].append(rec)
print({d: len(v) for d, v in ctd.items()}, "CTD rows per drug")


def ct_all(drug):
    out, token = [], None
    while True:
        prm = {"query.intr": drug, "pageSize": 200,
               "fields": "NCTId,BriefTitle,Phase,OverallStatus,HasResults,InterventionName,Condition"}
        if token:
            prm["pageToken"] = token
        req = urllib.request.Request("https://clinicaltrials.gov/api/v2/studies?" + urllib.parse.urlencode(prm),
                                     headers={"User-Agent": "python-urllib"})
        with urllib.request.urlopen(req, timeout=60) as r:
            js = json.load(r)
        out += js.get("studies", [])
        token = js.get("nextPageToken")
        if not token or len(out) >= 1000:
            return out


ct_cache = {d: ct_all(d) for d in drugs}
print({d: len(v) for d, v in ct_cache.items()}, "CT.gov studies per drug (intervention search)")

rows, trials = [], []
for _, x in new.iterrows():
    d_ids = name2ids[x.drug]
    c_ids = name2ids[x.candidate]
    other = sorted({rr for a in d_ids for b in c_ids for rr in pair_rel.get((a, b), [])})
    ct = toks(x.candidate)
    direct = [e for e in ctd[x.drug.lower()] if e.get("DirectEvidence") and match(x.candidate, e["DiseaseName"])]
    inferred = [e for e in ctd[x.drug.lower()] if not e.get("DirectEvidence") and match(x.candidate, e["DiseaseName"])]
    n_tr = 0
    for st in ct_cache[x.drug]:
        ps = st.get("protocolSection", {})
        conds = ps.get("conditionsModule", {}).get("conditions", [])
        title = ps.get("identificationModule", {}).get("briefTitle", "")
        if not any(match(x.candidate, c) for c in conds + [title]):
            continue
        n_tr += 1
        intr = [i.get("name", "") for i in ps.get("armsInterventionsModule", {}).get("interventions", [])]
        trials.append({"drug": x.drug, "candidate": x.candidate, "nct": ps.get("identificationModule", {}).get("nctId"),
                       "title": title, "phase": ",".join(ps.get("designModule", {}).get("phases", []) or []),
                       "status": ps.get("statusModule", {}).get("overallStatus"), "has_results": st.get("hasResults"),
                       "interventions": "; ".join(intr), "conditions": "; ".join(conds)})
    rows.append({"drug": x.drug, "relation": x.relation, "rank": x["rank"], "candidate": x.candidate,
                 "pair in PrimeKG (other rel)": "; ".join(other),
                 "CTD direct": "; ".join(sorted({f"{e['DirectEvidence']}:{e['DiseaseName']}" for e in direct})),
                 "CTD direct pmids": "; ".join(sorted({q for e in direct for q in e.get("PubMedIDs", "").split("|") if q}))[:300],
                 "CTD inferred (via genes)": "; ".join(sorted({f"{e['DiseaseName']}[{e.get('InferenceGeneSymbol','')}]" for e in inferred}))[:300],
                 "CT.gov trials matched": n_tr})

pd.DataFrame(rows).to_csv(f"{C.OUT}/T6_evidence_raw.csv", index=False)
pd.DataFrame(trials).to_csv(f"{C.OUT}/T6_trials.csv", index=False)
print(pd.DataFrame(rows).to_string())
print(f"{len(trials)} trial hits")
