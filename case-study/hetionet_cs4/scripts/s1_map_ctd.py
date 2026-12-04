"""Step 1: build the independent (literature-curated) answer key from CTD.

CTD chemical -> Hetionet Compound (DrugBank) via full InChIKey, fallback exact lowercase name/synonym.
CTD GeneID (Entrez) -> Hetionet Gene::<entrez>.
Keeps Homo sapiens rows whose InteractionActions is exactly one action: increases^expression -> CuG,
decreases^expression -> CdG. Drops rows whose Interaction sentence mentions an analog/metabolite form.

Writes out/ctd_key.npz (per relation: gene idx, compound idx, min PMID, n PMIDs) and out/s1_map.txt
"""
from __future__ import annotations

import csv
import re
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, "/home/anhlq/Documents/2026-ltt/case-study/hetionet_cs4/scripts")
from cs4_common import CS_DIR, OUT_DIR, ROOT, get_kg, open_ctd

LOG = open(f"{OUT_DIR}/s1_map.txt", "w")


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.write(s + "\n")


kg = get_kg()
comp = kg.compound_idx()
say(f"Hetionet: {kg.N} nodes, {len(comp)} Compound, {len(kg.gene_idx())} Gene")

# ---------------- DrugBank side: inchikey + names ----------------
db_by_key, db_by_name = {}, {}
with open(f"{ROOT}/fuselinker_plus/raw/drugbank_dhimmel/drugbank.tsv") as fh:
    for row in csv.DictReader(fh, delimiter="\t"):
        did = row["drugbank_id"]
        if row.get("inchikey"):
            db_by_key.setdefault(row["inchikey"].strip(), set()).add(did)
        if row.get("name"):
            db_by_name.setdefault(row["name"].strip().lower(), set()).add(did)
db2idx = {}
for i in comp:
    d = kg.drugbank_id(int(i))
    if d:
        db2idx[d] = int(i)
# Hetionet compound names are a second name source
het_name2idx = defaultdict(set)
for i in comp:
    nm = (kg.names.get(kg.ents[int(i)], {}).get("name") or "").strip().lower()
    if nm:
        het_name2idx[nm].add(int(i))
say(f"DrugBank rows: {len(db_by_key)} inchikeys, {len(db_by_name)} names; "
    f"Hetionet compounds with DrugBank id {len(db2idx)}")

# ---------------- CTD chemicals -> compound index ----------------
chem2idx, how = {}, defaultdict(int)
with open_ctd("CTD_chemicals.tsv.gz") as fh:
    hdr = None
    for line in fh:
        if line.startswith("#"):
            if line.startswith("# Fields:"):
                hdr = "next"
            elif hdr == "next":
                hdr = [c.strip() for c in line[1:].strip().split("\t")]
            continue
        if hdr is None or isinstance(hdr, str):
            continue
        f = line.rstrip("\n").split("\t")
        if len(f) < len(hdr):
            f += [""] * (len(hdr) - len(f))
        rec = dict(zip(hdr, f))
        cid = rec["ChemicalID"].replace("MESH:", "")
        hit = None
        ik = rec.get("InChIKey", "").strip().replace("InChIKey=", "")
        if ik and ik in db_by_key:
            ds = [d for d in db_by_key[ik] if d in db2idx]
            if len(ds) == 1:
                hit, k = db2idx[ds[0]], "inchikey"
        if hit is None:
            cand = [rec["ChemicalName"].strip().lower()]
            for s in (rec.get("MESHSynonyms", ""), rec.get("CTDCuratedSynonyms", "")):
                cand += [x.strip().lower() for x in s.split("|") if x.strip()]
            for nm in cand:
                ds = [d for d in db_by_name.get(nm, ()) if d in db2idx]
                if len(ds) == 1:
                    hit, k = db2idx[ds[0]], ("name" if nm == cand[0] else "synonym")
                    break
                if nm in het_name2idx and len(het_name2idx[nm]) == 1:
                    hit, k = next(iter(het_name2idx[nm])), ("hetname" if nm == cand[0] else "hetsyn")
                    break
        if hit is not None:
            chem2idx[cid] = hit
            how[k] += 1
say("CTD chemicals mapped:", len(chem2idx), dict(how),
    f"-> {len(set(chem2idx.values()))} distinct Hetionet compounds "
    f"({len(set(chem2idx.values())) / len(comp):.1%} of {len(comp)})")

entrez2idx = {}
for i in kg.gene_idx():
    e = kg.entrez(int(i))
    if e:
        entrez2idx[e] = int(i)

# ---------------- interactions ----------------
ACT = {"increases^expression": "CuG", "decreases^expression": "CdG"}
BAD = re.compile(r"\b(analog|metabolite)\b", re.I)
pairs = {r: defaultdict(lambda: [set(), 0]) for r in ACT.values()}  # (g,c) -> [pmids, n_rows]
pairs_any = {r: set() for r in ACT.values()}  # any organism, for the sensitivity analysis
n_rows = n_human = n_single = 0
with open_ctd("CTD_chem_gene_ixns.tsv.gz") as fh:
    hdr = None
    for line in fh:
        if line.startswith("#"):
            if line.startswith("# Fields:"):
                hdr = "next"
            elif hdr == "next":
                hdr = [c.strip() for c in line[1:].strip().split("\t")]
            continue
        if hdr is None or isinstance(hdr, str):
            continue
        f = line.rstrip("\n").split("\t")
        if len(f) < len(hdr):
            f += [""] * (len(hdr) - len(f))
        rec = dict(zip(hdr, f))
        n_rows += 1
        acts = rec["InteractionActions"].split("|")
        if len(acts) != 1 or acts[0] not in ACT:
            continue
        n_single += 1
        if BAD.search(rec["Interaction"]):
            continue
        ci = chem2idx.get(rec["ChemicalID"].replace("MESH:", ""))
        gi = entrez2idx.get(rec["GeneID"].strip())
        if ci is None or gi is None:
            continue
        rel = ACT[acts[0]]
        pairs_any[rel].add((gi, ci))
        if rec["Organism"] != "Homo sapiens":
            continue
        n_human += 1
        slot = pairs[rel][(gi, ci)]
        slot[0].update(int(p) for p in rec["PubMedIDs"].split("|") if p.strip().isdigit())
        slot[1] += 1
say(f"CTD ixn rows {n_rows}; single up/down-expression action {n_single}; mapped human rows {n_human}")

out = {}
for rel in ("CdG", "CuG"):
    d = pairs[rel]
    g = np.array([k[0] for k in d], np.int64)
    c = np.array([k[1] for k in d], np.int64)
    pmin = np.array([min(v[0]) if v[0] else 0 for v in d.values()], np.int64)
    pmax = np.array([max(v[0]) if v[0] else 0 for v in d.values()], np.int64)
    npm = np.array([len(v[0]) for v in d.values()], np.int64)
    nrow = np.array([v[1] for v in d.values()], np.int64)
    out[f"{rel}_g"], out[f"{rel}_c"] = g, c
    out[f"{rel}_pmin"], out[f"{rel}_pmax"] = pmin, pmax
    out[f"{rel}_npmid"], out[f"{rel}_nrow"] = npm, nrow
    ag = np.array([k[0] for k in pairs_any[rel]], np.int64)
    ac = np.array([k[1] for k in pairs_any[rel]], np.int64)
    out[f"{rel}_any_g"], out[f"{rel}_any_c"] = ag, ac
    say(f"{rel}: human-curated pairs {len(g)} ({len(set(g.tolist()))} genes, {len(set(c.tolist()))} compounds); "
        f"any-organism pairs {len(ag)}")
np.savez(f"{OUT_DIR}/ctd_key.npz", **out)
say("wrote", f"{OUT_DIR}/ctd_key.npz")
LOG.close()
