import csv, sys, re, collections as C, datetime as dt
DC=sys.argv[1]; MONDO=sys.argv[2]
R="/home/anhlq/Documents/2026-ltt/fuselinker_plus/raw"; F="/home/anhlq/Documents/2026-ltt/FuseLinker2026/fuselinker"
def tsv(p): return list(csv.DictReader(open(p), delimiter="\t"))
appr=tsv(f"{DC}/approval.tsv"); ident=tsv(f"{DC}/identifier.tsv"); omop=tsv(f"{DC}/omop.tsv"); dti=tsv(f"{DC}/dti.tsv")
name={r["id"]:r["name"] for r in tsv(f"{DC}/structures.tsv")}
first=C.defaultdict(lambda: None)
for r in appr:
    if r["type"]=="FDA" and r["approval"]:
        d=dt.date.fromisoformat(r["approval"])
        if first[r["struct_id"]] is None or d<first[r["struct_id"]]: first[r["struct_id"]]=d
db=C.defaultdict(set)
for r in ident:
    if r["id_type"]=="DRUGBANK_ID": db[r["struct_id"]].add(r["identifier"])
ind=C.defaultdict(list)
for r in omop:
    if r["relationship_name"] in ("indication","off-label use"): ind[r["struct_id"]].append(r)
tgt=C.defaultdict(set); tgtyear=C.defaultdict(lambda: 9999)
for r in dti:
    if r["organism"]=="Homo sapiens" and r["gene"]:
        for g in r["gene"].split("|"):
            k=(r["struct_id"],g); tgt[r["struct_id"]].add(g)
            y=int(r["dp_year"]) if r["dp_year"] else 9999; tgtyear[k]=min(tgtyear[k],y)
print("DrugCentral: structs with FDA approval",sum(1 for v in first.values() if v),"; with indication/off-label",len(ind),"; with human target",len(tgt))
def yrs(c0):
    s=[k for k,v in first.items() if v and v>=c0]; return s
# ---------------- HETIONET
hn=tsv(f"{R}/hetionet/hetionet-v1.0-nodes.tsv")
hcomp={r["id"].split("::")[1] for r in hn if r["kind"]=="Compound"}
hdis={r["id"].split("::")[1]:r["name"] for r in hn if r["kind"]=="Disease"}
hsym={r["name"]:r["id"] for r in hn if r["kind"]=="Gene"}
H=C.defaultdict(set); hdeg=C.Counter()
for sp in ["train","valid","test"]:
    for l in open(f"{F}/hetionet_aligned/{sp}.tsv"):
        h,r,t=l.rstrip("\n").split("\t"); H[r].add((h,t))
        if sp=="train": hdeg[h]+=1; hdeg[t]+=1
# DOID xrefs + ancestors
terms={}; cur=None
for l in open(f"{R}/disease_ontology/doid.obo"):
    l=l.strip()
    if l=="[Term]": cur={"x":set(),"p":set()}; continue
    if cur is None: continue
    if l.startswith("id: DOID:"): terms[l[4:]]=cur
    elif l.startswith("xref: UMLS_CUI:"): cur["x"].add("UMLS:"+l.split(":")[2].split()[0])
    elif l.startswith("xref: SNOMEDCT"): cur["x"].add("SCT:"+l.split(":")[-1].split()[0])
    elif l.startswith("is_a: DOID:"): cur["p"].add(l.split()[1])
    elif l.startswith("[Typedef]"): cur=None
x2doid=C.defaultdict(set)
for d,v in terms.items():
    for x in v["x"]: x2doid[x].add(d)
anc_cache={}
def anc(d):
    if d in anc_cache: return anc_cache[d]
    s={d}
    for p in terms.get(d,{}).get("p",()): s|=anc(p)
    anc_cache[d]=s; return s
def het_dis(r):
    ds=x2doid.get("UMLS:"+r["umls_cui"],set())|x2doid.get("SCT:"+r["snomed_conceptid"],set())
    out=set()
    for d in ds: out|={a for a in anc(d) if a in hdis}
    return out
known=H["CtD"]|H["CpD"]
print("\n== HETIONET: compounds",len(hcomp),"diseases",len(hdis),"CtD+CpD",len(known),"CbG",len(H["CbG"]))
s2h={s:(db[s]&hcomp) for s in db if db[s]&hcomp}
print("Het compounds matched to DrugCentral via DrugBank id:",len(set().union(*s2h.values())))
allp=set(); newp=set(); offl=set()
for s,dbs in s2h.items():
    for r in ind[s]:
        for d in het_dis(r):
            for c in dbs:
                p=("Compound::"+c,"Disease::"+d); allp.add(p)
                if p not in known: newp.add(p); 
                if p not in known and r["relationship_name"]=="off-label use": offl.add(p)
print("DrugCentral ind/off-label pairs among Het nodes:",len(allp),"| already CtD/CpD:",len(allp&known),"| absent (candidate new):",len(newp),"(off-label",len(offl),")")
# new compounds
for c0 in [dt.date(2017,1,1)]:
    news=yrs(c0); inh=[s for s in news if db[s]&hcomp]; notin=[s for s in news if not db[s]&hcomp]
    pairs=[(s,d) for s in notin for r in ind[s] for d in het_dis(r)]; pairs=set(pairs)
    withind={s for s,_ in pairs}
    tp=set((s,g) for s in notin for g in tgt[s] if g in hsym)
    print(f"FDA first approvals >= {c0}: {len(news)} | DrugBank id already a Het compound: {len(inh)} | new compounds: {len(notin)}")
    print(f"  new compounds with >=1 indication mapped to a Het disease: {len(withind)}; (compound,disease) pairs: {len(pairs)}")
    print(f"  new compounds with >=1 human target in Het genes: {len({s for s,_ in tp})}; pairs: {len(tp)}")
    dd=C.Counter(d for _,d in pairs); print("  top answer diseases:",[(hdis[d],n,hdeg['Disease::'+d]) for d,n in dd.most_common(8)])
    print("  answer-disease train degree median:",sorted(hdeg['Disease::'+d] for _,d in pairs)[len(pairs)//2] if pairs else None)
    print("  examples:",[(name[s],str(first[s])) for s in sorted(withind,key=lambda s:first[s])[-8:]])
# CbG for existing compounds
cbg=set(H["CbG"]); allb=set(); newb=set(); newb17=set()
for s,dbs in s2h.items():
    for g in tgt[s]:
        if g in hsym:
            for c in dbs:
                p=("Compound::"+c,hsym[g]); allb.add(p)
                if p not in cbg:
                    newb.add(p)
                    if tgtyear[(s,g)]!=9999 and tgtyear[(s,g)]>=2017: newb17.add(p)
print("DrugCentral human DTI pairs among Het nodes:",len(allb),"| already CbG:",len(allb&cbg),"| absent:",len(newb),"| absent AND earliest DrugCentral reference year>=2017:",len(newb17))
# ---------------- PRIMEKG
pn=tsv(f"{R}/primekg/nodes.tab")
pdrug={r["node_id"]:r["node_index"] for r in pn if r["node_type"]=="drug"}
pdis={}
for r in pn:
    if r["node_type"]=="disease":
        for m in r["node_id"].split("_"): pdis.setdefault(m,r["node_index"])
pgene={r["node_name"]:r["node_index"] for r in pn if r["node_type"]=="gene/protein"}
pname={r["node_index"]:r["node_name"] for r in pn}
x2m=C.defaultdict(set); cur=None
for l in open(MONDO):
    l=l.strip()
    if l.startswith("id: MONDO:"): cur=str(int(l.split(":")[2]))
    elif l.startswith("[Typedef]"): cur=None
    elif cur and l.startswith("xref: UMLS:"): x2m["UMLS:"+l.split(":")[2].split()[0]].add(cur)
    elif cur and l.startswith("xref: SCTID:"): x2m["SCT:"+l.split(":")[2].split()[0]].add(cur)
def pk_dis(r):
    ms=x2m.get("UMLS:"+r["umls_cui"],set())|x2m.get("SCT:"+r["snomed_conceptid"],set())
    return {pdis[m] for m in ms if m in pdis}
P=C.defaultdict(set); pdeg=C.Counter()
for sp in ["train","valid","test"]:
    for l in open(f"{F}/primekg/{sp}.tsv"):
        h,r,t=l.rstrip("\n").split("\t"); P[r].add((h,t))
        if sp=="train": pdeg[h]+=1; pdeg[t]+=1
print("\n== PRIMEKG: drugs",len(pdrug),"disease MONDO ids",len(pdis),"rels with indication:",[k for k in P if "ind" in k or "contra" in k or "off" in k])
pind=set()
for k in P:
    if k in ("indication","off-label use","drug_disease_indication") or "indication" in k or "off" in k:
        pind|=P[k]|{(b,a) for a,b in P[k]}
for c0 in [dt.date(2021,7,1)]:
    news=yrs(c0); inpk=[s for s in news if any(d in pdrug for d in db[s])]; notin=[s for s in news if not any(d in pdrug for d in db[s])]
    pairs=set((s,d) for s in notin for r in ind[s] for d in pk_dis(r)); withind={s for s,_ in pairs}
    tp=set((s,g) for s in notin for g in tgt[s] if g in pgene)
    print(f"FDA first approvals >= {c0}: {len(news)} | DrugBank id already a PrimeKG drug: {len(inpk)} | absent from PrimeKG: {len(notin)}")
    print(f"  absent drugs with >=1 indication/off-label mapped to PrimeKG disease: {len(withind)}; pairs {len(pairs)}")
    print(f"  absent drugs with >=1 human target in PrimeKG genes: {len({s for s,_ in tp})}; pairs {len(tp)}")
    print("  answer-disease train degree median:",sorted(pdeg[d] for _,d in pairs)[len(pairs)//2] if pairs else None, "; gene median:",sorted(pdeg[pgene[g]] for _,g in tp)[len(tp)//2] if tp else None)
    # in-PrimeKG drugs approved after cutoff: new indications?
    pp=set(); pk_known=0
    for s in inpk:
        for r in ind[s]:
            for d in pk_dis(r):
                for b in db[s]:
                    if b in pdrug:
                        q=(pdrug[b],d); pp.add(q)
    print(f"  drugs IN PrimeKG but first FDA-approved after cutoff: {len(inpk)}; their DrugCentral ind pairs mapped {len(pp)}; absent from PrimeKG indication/off-label edges {len(pp-pind)}")
    print("  examples absent:",[(name[s],str(first[s])) for s in sorted(withind,key=lambda s:first[s])[-10:]])
    for nm in ["lecanemab","donanemab","tirzepatide","aducanumab","semaglutide","sotorasib","resmetirom","zuranolone"]:
        ss=[s for s in name if name[s].lower()==nm]
        for s in ss: print("   ",nm,first[s],"DB",db[s],"inPrimeKG",any(d in pdrug for d in db[s]),"inHet",bool(db[s]&hcomp),"ind",[ (r['concept_name'],[pname[x] for x in pk_dis(r)]) for r in ind[s]][:4],"tgt",sorted(tgt[s])[:5])
# existing PrimeKG drugs: DrugCentral indications absent from PrimeKG (undated)
allpk=set()
for s in db:
    for b in db[s]:
        if b in pdrug:
            for r in ind[s]:
                for d in pk_dis(r): allpk.add((pdrug[b],d))
print("All DrugCentral ind/off-label pairs among PrimeKG nodes:",len(allpk),"| present as PrimeKG indication/off-label:",len(allpk&pind),"| absent:",len(allpk-pind))
# ---- detail for in-PrimeKG post-cutoff drugs
import json
prof=json.load(open(f"{F}/primekg/fp_names_rich.json"))
c0=dt.date(2021,7,1); news=yrs(c0); inpk=[s for s in news if any(d in pdrug for d in db[s])]
anyrel=set()
for k in P: anyrel|={frozenset(p) for p in P[k]}
rows=[]
for s in inpk:
    qi=[pdrug[b] for b in db[s] if b in pdrug][0]
    for r in ind[s]:
        for d in pk_dis(r):
            if (qi,d) in pind: continue
            dn=pname[d].lower(); txt=prof.get(qi,{}).get("profile","").lower()
            words=[w for w in re.findall(r"[a-z]{5,}",dn) if w not in ("disease","disorder","syndrome","carcinoma","cancer","chronic","acute","primary")]
            leak = dn in txt or (words and all(w in txt for w in words))
            rows.append((name[s],str(first[s]),pdeg[qi],pname[d],pdeg[d],frozenset((qi,d)) in anyrel,leak))
print("\nIn-PrimeKG post-cutoff drugs, absent indication pairs:",len(rows))
print(" query drug train degree median",sorted(r[2] for r in rows)[len(rows)//2],"| <=10:",sum(r[2]<=10 for r in rows),"| answer disease deg median",sorted(r[4] for r in rows)[len(rows)//2],"| pair linked by other rel in PrimeKG:",sum(r[5] for r in rows),"| disease named in drug profile (leak):",sum(r[6] for r in rows))
for r in sorted(rows,key=lambda r:r[1]): print("  ",r)
