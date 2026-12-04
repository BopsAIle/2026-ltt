import sys,os,collections,json
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from kg import *
T=load_k(); nodes=sorted(set(x[0] for x in T)|set(x[2] for x in T))
rich=json.load(open(K+'fp_names_rich.json')); NS=json.load(open(DL+'/../new_edge_sets.json'))
clean={tuple(x) for x in json.load(open(DL+'/../ded_strict_clean.json'))}
bytype=collections.defaultdict(list)
for n in nodes: bytype[typ(n)].append(n)
known=collections.defaultdict(set); indeg=collections.Counter(); outdeg=collections.Counter(); adj=collections.defaultdict(set)
for h,r,t,s in T:
    known[(r,'t',h)].add(t); known[(r,'h',t)].add(h)
    if s=='train': indeg[(r,t)]+=1; outdeg[(r,h)]+=1; adj[h].add(t); adj[t].add(h)
def ranks(q,r,direction,answers,ctype):
    kn=known[(r,'t' if direction=='tail' else 'h',q)]
    cs=[c for c in bytype[ctype] if c not in kn]
    out={}
    for nm,f in [('pop',(lambda c: indeg[(r,c)]) if direction=='tail' else (lambda c: outdeg[(r,c)])),('cn',None)]:
        sc={c:(f(c) if f else len(adj[q]&adj[c])+1e-3*(indeg[(r,c)] if direction=='tail' else outdeg[(r,c)])) for c in cs}
        rk=[]
        for a in answers:
            others=set(answers)-{a}; s=sc[a]
            gt=sum(1 for c in cs if c not in others and sc[c]>s); eq=sum(1 for c in cs if c not in others and sc[c]==s)-1
            rk.append(gt+1+eq/2)
        out[nm]=(round(sum(1/x for x in rk)/len(rk),3), sorted(rk)[:5], sum(x<=10 for x in rk))
    return out,len(cs)
ex=[('H00056','DISEASE_GENE','tail','gene'),('H00606','DISEASE_GENE','tail','gene'),('D00275','DRUG_EFFICACY_DISEASE','tail','dis'),('D00287','DRUG_EFFICACY_DISEASE','tail','dis'),('H00005','DRUG_EFFICACY_DISEASE','head','drug')]
for q,r,d,ct in ex:
    L=NS[r]['strict_post2020']
    ans=[t for h,t in L if h==q] if d=='tail' else [h for h,t in L if t==q]
    if r=='DRUG_EFFICACY_DISEASE':
        nc=[a for a in ans if ((q,a) if d=='tail' else (a,q)) in clean]
    else: nc=ans
    kn_train=[ (t if d=='tail' else h) for h,rr,t,s in T if rr==r and s=='train' and (h==q if d=='tail' else t==q)]
    o,n=ranks(q,r,d,ans,ct)
    print(q,rich[q]['name'],r,d,'| known train answers',len(kn_train),[rich[x]['name'][:20] for x in kn_train[:6]],'| new answers',len(ans),'clean',len(nc),'| cands',n,'|',o)
    print('    new answers:',[rich[a]['name'][:28] for a in ans[:12]])
