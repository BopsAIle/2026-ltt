"""CS8 strict CT.gov check. A pair counts only if a study (any type, any phase) has
  - the drug (or a listed synonym / code) in an INTERVENTION NAME, and
  - a disease keyword in a CONDITION or the brief title,
and the study is INTERVENTIONAL (observational / imaging studies are not treatment evidence).
Writes out/strict_cache.json {drug||disease: [ {nct, phase, start, title} ... ]} sorted best-first.
Usage: strict_ct.py pred_a.jsonl [pred_b.jsonl ...]
"""
import sys, os, json, re, urllib.parse, threading
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.path.dirname(__file__))
from evidence import get, ALIAS, PH

OUT = "/home/anhlq/Documents/2026-ltt/case-study/repurpose_cs8/out"
CACHE = f"{OUT}/strict_cache.json"
cache = json.load(open(CACHE)) if os.path.exists(CACHE) else {}
LOCK = threading.Lock()
SYN = {"sorafenib": ["sorafenib", "bay 43-9006", "bay43-9006", "nexavar"],
       "imatinib": ["imatinib", "sti571", "sti-571", "gleevec", "glivec"],
       "thalidomide": ["thalidomide", "thalomid"],
       "sildenafil": ["sildenafil", "viagra", "revatio"],
       "metformin": ["metformin"], "sirolimus": ["sirolimus", "rapamycin", "rapamune"],
       "valproic acid": ["valpro", "divalproex", "depakote"], "atorvastatin": ["atorvastatin", "lipitor"],
       "zidovudine": ["zidovudine", "azt"], "insulin regular": ["insulin"]}
CANCER = r"(cancer|carcinoma|neoplasm|tumou?r|malignan)"
KW = {"skin cancer": r"(skin cancer|melanoma|basal cell|squamous cell carcinoma of (the )?skin|cutaneous|merkel|skin neoplasm)",
      "hematologic cancer": r"(leuk|lymphoma|myeloma|myelodysplas|hematolog|haematolog)",
      "lymphatic system cancer": r"lymphoma", "bone cancer": r"(osteosarcoma|bone (cancer|sarcoma|tumou?r|neoplasm)|ewing|chondrosarcoma)",
      "brain cancer": r"(brain (cancer|tumou?r|neoplasm|metasta)|glioma|glioblastoma|astrocytoma|medulloblastoma|ependymoma)",
      "malignant glioma": r"(glioma|glioblastoma|astrocytoma)", "kidney cancer": r"(renal cell|kidney cancer|renal cancer|renal carcinoma|kidney neoplasm)",
      "liver cancer": r"(hepatocellular|liver cancer|hepatoma|liver neoplasm)", "urinary bladder cancer": r"(bladder|urothelial|transitional cell|urinary tract)",
      "testicular cancer": r"(testic|germ cell)", "peripheral nervous system neoplasm": r"(neuroblastoma|schwannoma|neurofibroma|peripheral nerve sheath)",
      "head and neck cancer": r"(head and neck|oral cavity|oropharyn|laryn|nasopharyn|salivary|hypopharyn)",
      "colon cancer": r"(colon|colorectal|rectal)", "lung cancer": r"(lung|nsclc|sclc|mesothelioma)",
      "muscle cancer": r"(rhabdomyosarcoma|leiomyosarcoma)", "sarcoma": r"(sarcoma|gist|gastrointestinal stromal)",
      "hypertension": r"hypertension", "Alzheimer's disease": r"(alzheimer)", "multiple sclerosis": r"multiple sclerosis",
      "acquired immunodeficiency syndrome": r"(hiv|aids|acquired immunodeficiency)", "epilepsy syndrome": r"(epilep|seizure)",
      "systemic scleroderma": r"(scleroderma|systemic sclerosis)", "type 2 diabetes mellitus": r"(type 2 diabetes|type ii diabetes|t2dm|diabetes mellitus, type 2|non-insulin)",
      "type 1 diabetes mellitus": r"(type 1 diabetes|type i diabetes|t1dm|diabetes mellitus, type 1)",
      "chronic kidney failure": r"(chronic kidney|chronic renal|end.stage renal|ckd|esrd)",
      "primary biliary cirrhosis": r"(primary biliary)", "germ cell cancer": r"germ cell"}

def disease_re(dis):
    if dis in KW: return KW[dis]
    m = re.match(r"(.*) cancer$", dis)
    if m: return rf"{re.escape(m.group(1))}.*{CANCER}|{CANCER}.*{re.escape(m.group(1))}"
    return re.escape(dis.lower().replace("'s disease", "")).replace(r"\ ", r"[ -]")

def strict(drug, dis):
    key = f"{drug}||{dis}"
    if key in cache: return cache[key]
    term = ALIAS.get(dis, dis)
    syn = SYN.get(drug.lower(), [drug.lower()])
    drx, dsx = re.compile("|".join(map(re.escape, syn)), re.I), re.compile(disease_re(dis), re.I)
    hits, token = [], None
    for _ in range(5):
        p = {"query.intr": drug, "query.cond": term, "pageSize": 200,
             "fields": "NCTId,Phase,StudyType,StartDate,BriefTitle,Condition,InterventionName"}
        if token: p["pageToken"] = token
        j = get("https://clinicaltrials.gov/api/v2/studies?" + urllib.parse.urlencode(p))
        for s in j.get("studies", []):
            ps = s["protocolSection"]; ds = ps.get("designModule", {})
            if ds.get("studyType") != "INTERVENTIONAL": continue
            iv = " | ".join(i.get("name", "") for i in ps.get("armsInterventionsModule", {}).get("interventions", []))
            title = ps["identificationModule"].get("briefTitle", "")
            cond = " | ".join(ps.get("conditionsModule", {}).get("conditions", []))
            if not drx.search(iv): continue
            if not (dsx.search(cond) or dsx.search(title)): continue
            hits.append({"nct": ps["identificationModule"]["nctId"], "title": title, "cond": cond[:200],
                         "phase": max([PH.get(x, 0) for x in ds.get("phases", [])] or [0]),
                         "start": ps.get("statusModule", {}).get("startDateStruct", {}).get("date", "9999")})
        token = j.get("nextPageToken")
        if not token: break
    hits.sort(key=lambda x: (-x["phase"], x["start"]))
    with LOCK: cache[key] = hits
    return hits

if __name__ == "__main__":
    pairs = set()
    for f in sys.argv[1:]:
        for l in open(f):
            r = json.loads(l)
            pairs.add((r["query"], r["candidate"]) if r["mode"] == "drug" else (r["candidate"], r["query"]))
    def safe(p):
        try: strict(*p)
        except Exception as ex: print("ERR", p, ex)
    with ThreadPoolExecutor(6) as ex: list(ex.map(safe, sorted(pairs)))
    json.dump(cache, open(CACHE, "w"), indent=1)
    print(len(cache), "pairs cached")
