"""CS8 evidence lookup: ClinicalTrials.gov API v2 + PubMed E-utilities, cached.

For a (drug, disease) pair:
  ct_n      : # CT.gov studies with intervention=drug and condition=disease
  ct_best   : one NCT id, preferring interventional, highest phase, then earliest start
  pm_n      : # PubMed records with drug and disease both in title/abstract
  pm_top    : PMIDs (relevance sort) for drug[tiab] AND disease[tiab] AND (repurpos* OR treat* OR therap*)
Only drug/disease names are sent; nothing about the user.
Usage: evidence.py pred_<tag>.jsonl [all]   ('all' = evaluate every non-train candidate, for the base rate)
"""
import sys, os, json, time, urllib.parse, urllib.request

OUT = "/home/anhlq/Documents/2026-ltt/case-study/repurpose_cs8/out"
CACHE = f"{OUT}/evidence_cache.json"
import threading
LOCK = threading.Lock(); NDONE = 0
cache = json.load(open(CACHE)) if os.path.exists(CACHE) else {}
UA = {"User-Agent": "kg-casestudy-script/0.1"}
# Disease Ontology names -> search terms CT.gov / PubMed understand better
ALIAS = {"lymphatic system cancer": "lymphoma", "hematologic cancer": "leukemia OR lymphoma OR myeloma",
         "peripheral nervous system neoplasm": "neuroblastoma", "epilepsy syndrome": "epilepsy",
         "acquired immunodeficiency syndrome": "HIV", "muscle cancer": "rhabdomyosarcoma",
         "urinary bladder cancer": "bladder cancer", "kidney cancer": "renal cell carcinoma",
         "liver cancer": "hepatocellular carcinoma", "primary biliary cirrhosis": "primary biliary cholangitis",
         "germ cell cancer": "germ cell tumor", "systemic scleroderma": "systemic sclerosis"}
PH = {"PHASE4": 4, "PHASE3": 3, "PHASE2": 2, "PHASE1": 1, "EARLY_PHASE1": 0.5}

def get(url):
    for i in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
                return json.loads(r.read())
        except Exception as e:
            time.sleep(2 + 3 * i); err = e
    raise err

def ctgov(drug, dis):
    q = urllib.parse.urlencode({"query.intr": drug, "query.cond": dis, "pageSize": 100, "countTotal": "true",
                                "fields": "NCTId,Phase,StudyType,StartDate,OverallStatus,BriefTitle"})
    j = get("https://clinicaltrials.gov/api/v2/studies?" + q)
    st = []
    for s in j.get("studies", []):
        p = s["protocolSection"]; ds = p.get("designModule", {})
        ph = max([PH.get(x, 0) for x in ds.get("phases", [])] or [0])
        st.append({"nct": p["identificationModule"]["nctId"], "title": p["identificationModule"].get("briefTitle", ""),
                   "type": ds.get("studyType", ""), "phase": ph,
                   "start": p.get("statusModule", {}).get("startDateStruct", {}).get("date", "9999")})
    st.sort(key=lambda x: (x["type"] != "INTERVENTIONAL", -x["phase"], x["start"]))
    return j.get("totalCount", len(st)), st[:3]

def pubmed(drug, dis):
    """Europe PMC (MEDLINE records only, title/abstract); NCBI E-utilities blocks this host."""
    fld = lambda x: f'(TITLE:"{x}" OR ABSTRACT:"{x}")'
    dterm = "(" + " OR ".join(fld(x.strip()) for x in dis.split(" OR ")) + ")"
    q = f"{fld(drug)} AND {dterm} AND SRC:MED"
    j = get("https://www.ebi.ac.uk/europepmc/webservices/rest/search?" +
            urllib.parse.urlencode({"query": q, "format": "json", "resultType": "lite", "pageSize": 5}))
    time.sleep(0.3)
    top = [(r.get("pmid"), r.get("pubYear"), r.get("title", "")[:120]) for r in j["resultList"]["result"] if r.get("pmid")]
    return int(j["hitCount"]), top

def lookup(drug, dis, lit=True):
    key = f"{drug}||{dis}"
    e = cache.get(key)
    term = ALIAS.get(dis, dis)
    if e is None:
        n, best = ctgov(drug, term)
        e = {"ct_n": n, "ct_best": best, "pm_n": None, "pm_top": [], "term": term}
    if lit and e["pm_n"] is None:
        e["pm_n"], e["pm_top"] = pubmed(drug, term)
    cache[key] = e
    with LOCK:
        global NDONE
        NDONE += 1
        if NDONE % 25 == 0:
            json.dump(dict(cache), open(CACHE + ".tmp", "w")); os.replace(CACHE + ".tmp", CACHE)
    return e

def safe(drug, dis, lit):
    try:
        return lookup(drug, dis, lit)
    except Exception as ex:
        return {"ct_n": -1, "ct_best": [], "pm_n": None, "pm_top": [], "err": repr(ex)}

if __name__ == "__main__":
    from concurrent.futures import ThreadPoolExecutor
    rows = [json.loads(l) for l in open(sys.argv[1])]
    LITK = int(os.environ.get("CS8_LITK", 20))
    pair = lambda r: (r["query"], r["candidate"]) if r["mode"] == "drug" else (r["candidate"], r["query"])
    with ThreadPoolExecutor(6) as ex:
        res = list(ex.map(lambda r: safe(*pair(r), r["rank"] <= LITK), rows))
    json.dump(cache, open(CACHE, "w"), indent=1)
    for r, e in zip(rows, res):
        ct = e["ct_best"][0] if e["ct_best"] else None
        pm = "-" if e["pm_n"] is None else str(e["pm_n"])
        print(f'{r["query"][:18]:18s} {r["rank"]:4d} {r["candidate"][:32]:32s} CT={e["ct_n"]:3d} '
              f'{(ct["nct"]+" P"+str(ct["phase"])) if ct else "-":16s} PM={pm:>5s} '
              f'{",".join(x[0] for x in e["pm_top"][:2])}  [{r["status"]}]')
