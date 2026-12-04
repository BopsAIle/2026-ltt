"""(6 threads) Fetch ChEMBL molecule record (text fields), mechanisms (targets) and drug_indication for each candidate name.
Usage: python -I n1_chembl_fetch.py candidates.json out.json   (ChEMBL REST API, CC BY-SA 3.0)"""
import sys, json, time, urllib.request, urllib.parse, re
API = "https://www.ebi.ac.uk/chembl/api/data"
def get(path, **q):
    url = f"{API}/{path}.json?" + urllib.parse.urlencode(q)
    for i in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "research-script"}), timeout=60) as r:
                return json.load(r)
        except Exception as e:
            time.sleep(3 * (i + 1)); err = e
    return {"error": str(err)}
rows = json.load(open(sys.argv[1])); out = {}
try: out = json.load(open(sys.argv[2]))
except Exception: pass
def one(r):
    nm = r["name"]
    base = re.sub(r"-[a-z]{4}$", "", nm)
    m = get("molecule", pref_name__iexact=base, limit=5).get("molecules", [])
    if not m:
        m = get("molecule", molecule_synonyms__molecule_synonym__iexact=base, limit=5).get("molecules", [])
    rec = {"query": base, "found": bool(m)}
    if m:
        mol = m[0]; cid = mol["molecule_chembl_id"]
        rec.update({k: mol.get(k) for k in ["molecule_chembl_id", "pref_name", "max_phase", "first_approval", "molecule_type",
                    "usan_stem", "usan_stem_definition", "usan_substem", "usan_year", "indication_class", "therapeutic_flag", "natural_product"]})
        rec["synonyms"] = sorted({(s["molecule_synonym"], s["syn_type"]) for s in mol.get("molecule_synonyms") or []})
        props = mol.get("molecule_properties") or {}
        rec["mw"] = props.get("full_mwt"); rec["structure_type"] = mol.get("structure_type")
        hier = (mol.get("molecule_hierarchy") or {}).get("parent_chembl_id") or cid
        mech = get("mechanism", molecule_chembl_id=hier, limit=50).get("mechanisms", [])
        rec["mechanisms"] = [{k: x.get(k) for k in ["mechanism_of_action", "action_type", "target_chembl_id"]} for x in mech]
        ind = get("drug_indication", molecule_chembl_id=hier, limit=200).get("drug_indications", [])
        rec["indications"] = [{k: x.get(k) for k in ["mesh_id", "mesh_heading", "efo_id", "efo_term", "max_phase_for_ind"]} for x in ind]
    return nm, rec
from concurrent.futures import ThreadPoolExecutor
todo = [r for r in rows if r["name"] not in out]
with ThreadPoolExecutor(6) as ex:
    for i, (nm, rec) in enumerate(ex.map(one, todo)):
        out[nm] = rec
        if i % 20 == 0: json.dump(out, open(sys.argv[2], "w"), indent=1)
json.dump(out, open(sys.argv[2], "w"), indent=1)
print("done", len(out), "found", sum(v["found"] for v in out.values()))
