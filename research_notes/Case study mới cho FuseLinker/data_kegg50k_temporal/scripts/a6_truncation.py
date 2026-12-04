import sys,os,collections,re,json
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from kg import *
from kg import _rows
T=load_k(); nodes=set(x[0] for x in T)|set(x[2] for x in T)
S17=snapshot('2017');S20=snapshot('2020');C=current_sources()
gene_list=set('HSA:'+l.split('\t')[0].split(':')[1] for l in open('/home/anhlq/Documents/2026-ltt/fuselinker_plus/raw/kegg/hsa.tsv'))
res={}
for r in ['DRUG_TARGET_GENE','DISEASE_GENE','NETWORK_GENE']:
    E=[(h,t,s) for h,rr,t,s in T if rr==r]
    ref=S20[r]|S17.get(r,set())|C[r]
    by=collections.defaultdict(set)
    for a,b in ref: by[a].add(b)
    cnt=collections.Counter(); trunc=[]
    for h,t,s in E:
        if (h,t) in ref: cnt['ok']+=1; continue
        cands=[g for g in by[h] if g[:-1]==t]
        if cands: cnt['trunc_'+s]+=1; trunc.append((h,t,cands[0],s))
        else: cnt['other_'+s]+=1
    print(r,dict(cnt))
    res[r]=trunc
# truncated gene ids: are they real genes? degree in K50k
tr=res['DRUG_TARGET_GENE']; tg=collections.Counter(t for h,t,c,s in tr)
print('distinct truncated gene ids',len(tg),'exist in current KEGG hsa list:',sum(g in gene_list for g in tg))
deg=collections.Counter(); 
for h,rr,t,s in T: deg[t]+=1; deg[h]+=1
onlyfake=[g for g in tg if all(rr=='DRUG_TARGET_GENE' for h,rr,t,s in T if t==g)]
print('truncated-id gene nodes whose only edges are DTG:',len(onlyfake))
print('correct targets already in K50k as nodes',sum(c in nodes for h,t,c,s in tr),'/',len(tr), '| correct (drug,c) edge present in K50k', sum(any(x==(h,'DRUG_TARGET_GENE',c) for x in [(a,b,cc) for a,b,cc,ss in T]) for h,t,c,s in tr[:0]))
Kset={(h,r,t) for h,r,t,s in T}
print('correct edge (drug,DTG,c) present elsewhere in K50k:',sum((h,'DRUG_TARGET_GENE',c) in Kset for h,t,c,s in tr))
json.dump(res,open(DL+'/../truncated_edges.json','w'))
# DTP: does K50k DTP include pathways reachable only via truncated gene?
