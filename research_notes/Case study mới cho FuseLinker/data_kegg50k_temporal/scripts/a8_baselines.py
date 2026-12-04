# no-learning baselines on the strict post-2020 new edges (filtered full ranking, both directions)
import sys,os,collections,json
import numpy as np
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from kg import *
T=load_k(); nodes=sorted(set(x[0] for x in T)|set(x[2] for x in T))
bytype=collections.defaultdict(list)
for n in nodes: bytype[typ(n)].append(n)
train=[(h,r,t) for h,r,t,s in T if s=='train']
known=collections.defaultdict(set)   # (r,'t',h)->tails ; (r,'h',t)->heads
for h,r,t,s in T: known[(r,'t',h)].add(t); known[(r,'h',t)].add(h)
NS=json.load(open(DL+'/../new_edge_sets.json'))
adj=collections.defaultdict(set)
for h,r,t in train: adj[h].add(t); adj[t].add(h)
indeg=collections.Counter(); outdeg=collections.Counter()
for h,r,t in train: indeg[(r,t)]+=1; outdeg[(r,h)]+=1
RT={'DRUG_TARGET_GENE':('drug','gene'),'DRUG_EFFICACY_DISEASE':('drug','dis'),'DISEASE_GENE':('dis','gene'),'NETWORK_GENE':('net','gene'),'DISEASE_NETWORK':('dis','net')}
def metrics(ranks):
    a=np.array(ranks,float); return dict(n=len(a),MRR=round(float((1/a).mean()),4),H1=round(float((a<=1).mean()),3),H10=round(float((a<=10).mean()),3),H50=round(float((a<=50).mean()),3),medrank=float(np.median(a)))
res={}
for r,(ht,tt) in RT.items():
    E=[tuple(e) for e in NS[r]['strict_post2020']]
    if not E: continue
    newq=collections.defaultdict(set)
    for h,t in E: newq[('t',h)].add(t); newq[('h',t)].add(h)
    for direction in ['tail','head']:
        R={'pop':[],'cn':[]}
        for h,t in E:
            if direction=='tail': q,ans,cands,kn,nq=h,t,bytype[tt],known[(r,'t',h)],newq[('t',h)]; popf=lambda c:indeg[(r,c)]
            else: q,ans,cands,kn,nq=t,h,bytype[ht],known[(r,'h',t)],newq[('h',t)]; popf=lambda c:outdeg[(r,c)]
            cs=[c for c in cands if c==ans or (c not in kn and c not in nq)]
            for name in R:
                if name=='pop': sc={c:popf(c) for c in cs}
                else: sc={c:len(adj[q]&adj[c])+1e-3*popf(c) for c in cs}  # common train neighbours (any relation), pop tiebreak
                s=sc[ans]; gt=sum(1 for c in cs if sc[c]>s); eq=sum(1 for c in cs if sc[c]==s)-1
                R[name].append(gt+1+eq/2)   # mean rank for ties
        res[(r,direction)]={k:metrics(v) for k,v in R.items()}
        print(r,direction,len(cs),res[(r,direction)])
