import json, ast, sys, collections as C
V1="/home/anhlq/Documents/2026-ltt/fuselinker_plus/raw/suppkg_v1/supp_kg.json"
LOC="/home/anhlq/Documents/2026-ltt/FuseLinker2026/fuselinker/suppkg_v1"
V2=sys.argv[1]; SX=sys.argv[2]
SYM={"COEXISTS_WITH","INTERACTS_WITH"}
def canon(h,r,t): return (min(h,t),r,max(h,t)) if r in SYM else (h,r,t)
# local
loc=set(); deg=C.Counter(); trnodes=set(); allnodes=set(); locpairs=set()
for sp in ["train","valid","test"]:
    for l in open(f"{LOC}/{sp}.tsv"):
        h,r,t=l.rstrip("\n").split("\t"); loc.add(canon(h,r,t)); locpairs.add(frozenset((h,t))); allnodes|={h,t}
        if sp=="train": deg[h]+=1; deg[t]+=1; trnodes|={h,t}
RELS={r for _,r,_ in loc}
d=json.load(open(V1))
v1=set(); v1sent=set(); v1pairs=set(); terms={n["id"]:n["terms"][0] for n in d["nodes"]}; sem={n["id"]:n["semtypes"] for n in d["nodes"]}
for e in d["links"]:
    v1.add(canon(e["source"],e["key"],e["target"])); v1pairs.add(frozenset((e["source"],e["target"])))
    for x in e["relations"]: v1sent.add(x["sentence"].strip())
del d
print("local triples",len(loc),"nodes",len(allnodes),"train nodes",len(trnodes),"rels",len(RELS))
print("v1 triples (canon)",len(v1))
v2=collections_v2=C.defaultdict(set); v2nodes=set()
for l in open(V2):
    h,t,rest=l.split(" ",2); dd=ast.literal_eval(rest.strip())
    for r,s in dd.items(): v2[canon(h,r,t)].add(s.strip())
    v2nodes|={h,t}
print("v2 unique canon triples",len(v2),"nodes",len(v2nodes))
newtrip=[k for k in v2 if k not in v1]
print("v2 triples not in v1 (any pred)",len(newtrip))
inrel=[k for k in newtrip if k[1] in RELS]
print(" ... of local 15 preds",len(inrel))
both_tr=[k for k in inrel if k[0] in trnodes and k[2] in trnodes]
print(" ... both endpoints local train nodes",len(both_tr))
newpair=[k for k in both_tr if frozenset((k[0],k[2])) not in locpairs and frozenset((k[0],k[2])) not in v1pairs]
print(" ... and pair unlinked in v1 & local (new pair)",len(newpair))
# all sentences new?
newsent=[k for k in newpair if all(s not in v1sent for s in v2[k])]
print(" ... with all sentences absent from v1",len(newsent))
rc=C.Counter(k[1] for k in newpair); print(" by rel",rc.most_common())
# multi-sentence support
ms=[k for k in newpair if len(v2[k])>=2]; print(" ... with >=2 distinct sentences",len(ms), C.Counter(k[1] for k in ms).most_common(6))
# FL++ regime: query low degree, answer hub
def dq(k):
    a,b=deg[k[0]],deg[k[2]]; return min(a,b),max(a,b)
lo=[k for k in newpair if dq(k)[0]<=5 and dq(k)[1]>=50]; print(" ... low-deg (<=5) node + hub (>=50) answer",len(lo), C.Counter(k[1] for k in lo).most_common(6))
# Supplements (DC nodes) specifically
dc=[k for k in newpair if k[0].startswith("DC") or k[2].startswith("DC")]; print(" ... touching a DC (iDISK supplement) node",len(dc), C.Counter(k[1] for k in dc).most_common(6))
dct=[k for k in dc if k[1] in ("TREATS","PREVENTS") ]; print("   DC TREATS/PREVENTS",len(dct)); 
dci=[k for k in dc if k[1]=="INTERACTS_WITH"]; print("   DC INTERACTS_WITH",len(dci))
for k in sorted(ms, key=lambda k:-len(v2[k]))[:12]: print("   ex",terms.get(k[0],k[0]),k[1],terms.get(k[2],k[2]),len(v2[k]))
# v2 new nodes
nn=v2nodes-set(terms); print("v2 nodes not in v1",len(nn))
# ---- supp.ai
cm=json.load(open(f"{SX}/cui_metadata.json")); sd=json.load(open(f"{SX}/sentence_dict.json")); pm=json.load(open(f"{SX}/paper_metadata.json"))
types=C.Counter(v["ent_type"] for v in cm.values()); print("supp.ai agents",len(cm),types)
cuis=set(cm); print("supp.ai CUIs in local suppkg_v1 nodes",len(cuis&allnodes),"in train nodes",len(cuis&trnodes))
# Note: suppkg DC ids are iDISK, supp.ai uses UMLS CUIs for supplements
tot=0; inboth=0; linked=0; inter=0; newp=[]; yr=C.Counter()
for key,sents in sd.items():
    a,b=key.split("-"); tot+=1
    if a in trnodes and b in trnodes:
        inboth+=1; p=frozenset((a,b))
        if p in locpairs or p in v1pairs:
            linked+=1
            if canon(a,"INTERACTS_WITH",b) in v1 or canon(a,"INTERACTS_WITH",b) in loc: inter+=1
        else:
            ys=[pm[s["paper_id"]]["year"] for s in sents if s["paper_id"] in pm and pm[s["paper_id"]].get("year")]
            newp.append((a,b,min(ys) if ys else None,len(sents)))
print("supp.ai interactions",tot,"both in local train nodes",inboth,"already linked any rel",linked,"of which INTERACTS_WITH",inter,"unlinked",len(newp))
yc=C.Counter((y if y and y<2021 else ("2021+" if y else None)) for _,_,y,_ in newp)
print(" unlinked by earliest year: <2010",sum(v for k,v in yc.items() if isinstance(k,int) and k<2010),"2010-2020",sum(v for k,v in yc.items() if isinstance(k,int) and k>=2010),"2021+",yc["2021+"],"none",yc[None])
print(" unlinked with >=2 sentences",sum(1 for x in newp if x[3]>=2))
lo=[x for x in newp if min(deg[x[0]],deg[x[1]])<=5 and max(deg[x[0]],deg[x[1]])>=50]; print(" unlinked low-deg + hub",len(lo))
sup=[x for x in newp if cm[x[0]]["ent_type"]=="supplement" or cm[x[1]]["ent_type"]=="supplement"]; print(" unlinked with a supplement-typed agent",len(sup))
# all years of supp.ai sentences
ally=C.Counter(); 
for key,sents in sd.items():
    for s in sents:
        y=pm.get(s["paper_id"],{}).get("year"); ally[(y//5*5) if y else None]+=1
print(" supp.ai sentence years by 5y bin",sorted(ally.items(), key=lambda x:(x[0] is None, x[0] or 0)))
