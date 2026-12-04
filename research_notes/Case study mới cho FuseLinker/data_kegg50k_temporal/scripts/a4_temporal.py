import sys,os,collections,json
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from kg import *
T=load_k(); nodes=set(x[0] for x in T)|set(x[2] for x in T)
byrel=collections.defaultdict(set); split={}
for h,r,t,s in T: byrel[r].add((h,t)); split[(h,r,t)]=s
C=current_sources(); S17=snapshot('2017'); S20=snapshot('2020')
inK=lambda E:{(a,b) for a,b in E if a in nodes and b in nodes}
print('rel | K50k | recall_in_2020 | 2017: inK-nodes, frac in K50k | 2020: inK-nodes, frac in K50k | current-not-K50k: total, in2020(ambig), post2020(strict)')
out={}
for r in ['DRUG_TARGET_GENE','DRUG_EFFICACY_DISEASE','DISEASE_GENE','NETWORK_GENE','DISEASE_NETWORK']:
    E=byrel[r]; s17=inK(S17.get(r,set())); s20=inK(S20.get(r,set())); cur=inK(C[r] if r in C else C[r+'|netflat'])
    new=cur-E; amb=new&s20; strict=new-s20
    # omissions: in both 2017 and 2020 (stable) but not in K50k
    st=s17&s20
    print(r,len(E),'%.3f'%(len(E&S20.get(r,set()))/len(E)), len(s17),'%.3f'%(len(s17&E)/max(1,len(s17))), len(s20),'%.3f'%(len(s20&E)/max(1,len(s20))),
          '| stable17&20:',len(st),'%.3f inK50k'%(len(st&E)/max(1,len(st))),'| new',len(new),len(amb),len(strict))
    out[r]={'strict':sorted(strict),'ambig':sorted(amb)}
# test-split check: are K50k edges absent from 2020 snapshot? (by split)
for r in ['DRUG_TARGET_GENE','DRUG_EFFICACY_DISEASE','DISEASE_GENE']:
    c=collections.Counter((split[(h,r,t)], (h,t) in S20[r]) for h,t in byrel[r]); print(r,dict(c))
json.dump(out,open(os.path.join(DL,'..','new_edges_medicus.json'),'w'))
