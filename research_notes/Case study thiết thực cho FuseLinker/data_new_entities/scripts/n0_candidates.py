"""Build candidate new-drug list: FDA 2026 novel approvals (+ DrugCentral first FDA approvals >= 2021-07-01)
and check presence in PrimeKG / Hetionet / Kegg50k by DrugBank id (DrugCentral) and by normalised name."""
import sys, json, datetime as dt, collections as C
sys.path.insert(0, sys.argv[1]); from common import *
FDA = sys.argv[2]; OUT = sys.argv[3]
pk = primekg_nodes()
pk_db = {r["node_id"]: r for r in pk if r["node_type"] == "drug"}
pk_name = {norm(r["node_name"]): r for r in pk if r["node_type"] == "drug"}
hn = het_nodes(); het_db = {r["id"].split("::")[1] for r in hn if r["kind"] == "Compound"}
het_name = {norm(r["name"]) for r in hn if r["kind"] == "Compound"}
kn = kegg_names(); kfirst = {norm(v).split()[0] for v in kn.values()}; kname = {norm(v) for v in kn.values()}
def first_word_in_kegg(n): return norm(n).split()[0] in kfirst
# DrugCentral
appr = tsv(f"{DC}/approval.tsv"); ident = tsv(f"{DC}/identifier.tsv")
name = {r["id"]: r["name"] for r in tsv(f"{DC}/structures.tsv")}
first = {}
for r in appr:
    if r["type"] == "FDA" and r["approval"]:
        d = dt.date.fromisoformat(r["approval"])
        if r["struct_id"] not in first or d < first[r["struct_id"]]: first[r["struct_id"]] = d
db = C.defaultdict(set)
for r in ident:
    if r["id_type"] == "DRUGBANK_ID": db[r["struct_id"]].add(r["identifier"])
dcname2db = {norm(name[s]): db[s] for s in db if s in name}
rows = []
for r in tsv(FDA):
    ing = r["ingredient"]; n = norm(ing)
    dbs = dcname2db.get(n, set())
    in_pk = bool(dbs & set(pk_db)) or n in pk_name
    rows.append(dict(src="FDA2026", name=ing, date=r["approval_date"], drugbank=sorted(dbs),
                     in_primekg=in_pk, in_het=bool(dbs & het_db) or n in het_name,
                     in_kegg50k=n in kname or first_word_in_kegg(ing), use=r["fda_use_paraphrased"]))
for s, d in first.items():
    if d >= dt.date(2021, 7, 1):
        n = norm(name[s]); dbs = db.get(s, set())
        rows.append(dict(src="DrugCentral", name=name[s], date=str(d), drugbank=sorted(dbs),
                         in_primekg=bool(dbs & set(pk_db)) or n in pk_name,
                         in_het=bool(dbs & het_db) or n in het_name,
                         in_kegg50k=n in kname or first_word_in_kegg(name[s])))
json.dump(rows, open(OUT, "w"), indent=1)
for src in ["FDA2026", "DrugCentral"]:
    R_ = [r for r in rows if r["src"] == src]
    print(src, "n", len(R_), "in PrimeKG", sum(r["in_primekg"] for r in R_), "in Het", sum(r["in_het"] for r in R_),
          "in Kegg50k(name/first word)", sum(r["in_kegg50k"] for r in R_),
          "absent from all 3", sum(not (r["in_primekg"] or r["in_het"] or r["in_kegg50k"]) for r in R_))
print("FDA2026 in PrimeKG:", [r["name"] for r in rows if r["src"] == "FDA2026" and r["in_primekg"]])
print("FDA2026 in Kegg50k:", [r["name"] for r in rows if r["src"] == "FDA2026" and r["in_kegg50k"]])
print("FDA2026 in DrugCentral(with DrugBank id):", sum(bool(r["drugbank"]) for r in rows if r["src"] == "FDA2026"))
