import sys,os,collections,re,json
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from kg import *
T=load_k(); nodes=set(x[0] for x in T)|set(x[2] for x in T)
Kset={(h,r,t) for h,r,t,s in T}; train=[(h,r,t) for h,r,t,s in T if s=='train']
S17=snapshot('2017');S20=snapshot('2020');C=current_sources()
C['DISEASE_NETWORK']=C['DISEASE_NETWORK|netflat']
trunc=json.load(open(DL+'/../truncated_edges.json'))
tr_fix={(h,c) for h,t,c,s in trunc['DRUG_TARGET_GENE']}
names={}
for f in ['list_drug.tsv','list_disease.tsv','list_network.tsv']:
    for l in open(DL+'/'+f): a,b=l.rstrip('\n').split('\t',1); names[a.split(':')[-1]]=b.split(';')[0][:50]
rich=json.load(open(K+'fp_names_rich.json'))
nm=lambda x: rich.get(x,{}).get('name') or names.get(x,x)
out={}; rows=[]
for r in ['DRUG_TARGET_GENE','DRUG_EFFICACY_DISEASE','DISEASE_GENE','NETWORK_GENE','DISEASE_NETWORK']:
    cur={(a,b) for a,b in C[r] if a in nodes and b in nodes}
    new=[e for e in cur if (e[0],r,e[1]) not in Kset]
    strict=[e for e in new if e not in S20[r]]
    mid=[e for e in new if e in S20[r] and (r not in S17 or e not in S17[r]) and e not in tr_fix]
    old=[e for e in new if e in S20[r] and r in S17 and e in S17[r] and e not in tr_fix]
    fix=[e for e in new if e in tr_fix]
    out[r]={'strict_post2020':sorted(strict),'added_2018_2020_or_omitted':sorted(mid),'present_2017_omitted':sorted(old),'truncation_fix':sorted(fix)}
    print(f'{r:24s} current-in-K50k-nodes {len(cur):6d} | not in K50k {len(new):5d} = strict {len(strict):5d} + 2018-20 {len(mid):4d} + in2017 {len(old):4d} + trunc-fix {len(fix):4d}')
json.dump(out,open(DL+'/../new_edge_sets.json','w'),indent=0)
# heads with most strict-new edges
for r in ['DRUG_EFFICACY_DISEASE','DISEASE_GENE','DRUG_TARGET_GENE']:
    c=collections.Counter(h for h,t in out[r]['strict_post2020']); ct=collections.Counter(t for h,t in out[r]['strict_post2020'])
    print(r,'heads w/ new',len(c),'top heads',[(h,nm(h),n) for h,n in c.most_common(6)])
    print('   top tails',[(t,nm(t),n) for t,n in ct.most_common(6)])
