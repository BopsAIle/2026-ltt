import json, ast, sys, collections as C
V1="/home/anhlq/Documents/2026-ltt/fuselinker_plus/raw/suppkg_v1/supp_kg.json"; LOC="/home/anhlq/Documents/2026-ltt/FuseLinker2026/fuselinker/suppkg_v1"; V2=sys.argv[1]
SYM={"COEXISTS_WITH","INTERACTS_WITH"}
def canon(h,r,t): return (min(h,t),r,max(h,t)) if r in SYM else (h,r,t)
deg=C.Counter(); tr=set(); locpairs=set()
for sp in ["train","valid","test"]:
    for l in open(f"{LOC}/{sp}.tsv"):
        h,r,t=l.rstrip("\n").split("\t"); locpairs.add(frozenset((h,t)))
        if sp=="train": deg[h]+=1; deg[t]+=1; tr|={h,t}
d=json.load(open(V1)); sem={n["id"]:set(n["semtypes"]) for n in d["nodes"]}; term={n["id"]:n["terms"][0] for n in d["nodes"]}
v1=set(canon(e["source"],e["key"],e["target"]) for e in d["links"]); v1p=set(frozenset((e["source"],e["target"])) for e in d["links"]); del d
v2=C.defaultdict(set); v2sem={}
for l in open(V2):
    h,t,rest=l.split(" ",2)
    for r,s in ast.literal_eval(rest.strip()).items(): v2[canon(h,r,t)].add(s.strip())
DIS={"dsyn","neop","mobd","patf","sosy"}; DRUG={"phsu","orch","antb","clnd"}
GEN={"C0030705","C0009932","C1515075","C0242485","C0018684","C0027361","C0086418","C0034721","C0026809","C0025929","C0008976","C0013227"}  # patient, control group, supplementation, measurement, health, person, humans, rattus, mice, ...
def ok(x): return x not in GEN
new=[k for k in v2 if k not in v1 and frozenset((k[0],k[2])) not in v1p and frozenset((k[0],k[2])) not in locpairs and k[0] in tr and k[2] in tr and ok(k[0]) and ok(k[2])]
A=[k for k in new if k[1] in ("TREATS","PREVENTS") and k[0].startswith("DC") and sem.get(k[2],set())&DIS]
B=[k for k in new if k[1]=="INTERACTS_WITH" and ((k[0].startswith("DC") and sem.get(k[2],set())&DRUG and not k[2].startswith("DC")) or (k[2].startswith("DC") and sem.get(k[0],set())&DRUG and not k[0].startswith("DC")))]
for nm,L in [("A: supplement(DC) TREATS/PREVENTS disease",A),("B: supplement(DC) INTERACTS_WITH drug(CUI phsu/orch)",B)]:
    def q(k): return k[0] if k[0].startswith("DC") else k[2]
    def a(k): return k[2] if k[0].startswith("DC") else k[0]
    print(nm,len(L),"| >=2 sentences",sum(len(v2[k])>=2 for k in L),"| query(DC) train deg<=5:",sum(deg[q(k)]<=5 for k in L),"| ..and answer deg>=50:",sum(deg[q(k)]<=5 and deg[a(k)]>=50 for k in L),"| answer deg median",sorted(deg[a(k)] for k in L)[len(L)//2])
    for k in sorted(L,key=lambda k:-len(v2[k]))[:10]: print("   ",term.get(q(k)),"->",term.get(a(k)),k[1],"nsent",len(v2[k]),"qdeg",deg[q(k)],"adeg",deg[a(k)])
# new nodes in v2: DC supplements unseen in v1, with edges to train nodes
v1n=set(sem); nn=C.Counter()
for k in v2:
    for x,y in ((k[0],k[2]),(k[2],k[0])):
        if x not in v1n and y in tr: nn[x]+=1
print("v2 nodes absent from v1 with >=1 edge to a local train node:",len(nn),"| DC among them",sum(1 for x in nn if x.startswith("DC")),"| with >=5 such edges",sum(1 for x,c in nn.items() if c>=5))
