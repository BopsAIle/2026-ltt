import json, csv, sys, collections as C, bisect
csv.field_size_limit(10**9)
pm=json.load(open(sys.argv[1]+"/paper_metadata.json"))
by=C.defaultdict(list)
for v in pm.values():
    if v.get("pmid") and v.get("year") and v["year"]>=2010: by[v["year"]].append(v["pmid"])
# PMID that marks start of year ~ 5th percentile of that year's pmids
start={y:sorted(p)[len(p)//20] for y,p in by.items() if len(p)>200}
print("approx first PMID per pub year:",sorted(start.items()))
LOC="/home/anhlq/Documents/2026-ltt/FuseLinker2026/fuselinker/suppkg_v1"
first=C.defaultdict(lambda: 10**9); split={}
for r in csv.DictReader(open(f"{LOC}/fp_provenance.tsv"),delimiter="\t"):
    k=(r["head"],r["relation"],r["tail"]); first[k]=min(first[k],int(r["pmid"])); split[k]=r["split"]
ys=sorted(start)
def yr(p):
    y=None
    for yy in ys:
        if p>=start[yy]: y=yy
    return y if y else "<2010"
c=C.Counter((yr(p)) for p in first.values()); print("triples by year of earliest PMID:",sorted(c.items(),key=lambda x:str(x[0])))
cs=C.Counter((split[k], yr(p) in (2019,2020)) for k,p in first.items()); print("split x (first seen 2019-2020):",cs)
