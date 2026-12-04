import sys,os,collections,json,re
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from kg import *
T=load_k(); Kset={(h,r,t) for h,r,t,s in T}
rich=json.load(open(K+'fp_names_rich.json'))
NS=json.load(open(DL+'/../new_edge_sets.json'))
drugs=[n for n in rich if typ(n)=='drug']
stem=lambda d: re.split(r'[\s,(]',rich[d]['name'].lower())[0]
bystem=collections.defaultdict(set)
for d in drugs: bystem[stem(d)].add(d)
tg=collections.defaultdict(set)
for h,r,t,s in T:
    if r=='DRUG_TARGET_GENE': tg[h].add(t)
ded_known=collections.defaultdict(set)
for h,r,t,s in T:
    if r=='DRUG_EFFICACY_DISEASE': ded_known[t].add(h)
ded_train=collections.defaultdict(set)
for h,r,t,s in T:
    if r=='DRUG_EFFICACY_DISEASE' and s=='train': ded_train[t].add(h)
E=[tuple(e) for e in NS['DRUG_EFFICACY_DISEASE']['strict_post2020']]
c=collections.Counter()
clean=[]
for d,h in E:
    sib_name=(bystem[stem(d)]-{d})&ded_train[h]
    sib_tg=({x for x in ded_train[h] if x!=d and tg[x] and tg[x]==tg[d]})
    c['name_sib']+=bool(sib_name); c['target_sib']+=bool(sib_tg); c['any']+=bool(sib_name or sib_tg)
    if not (sib_name or sib_tg): clean.append((d,h))
    c['drug_has_any_ded_in_K50k']+=any((d,'DRUG_EFFICACY_DISEASE',x) in Kset for x in [t for _,r,t,s in T if False])
dd=collections.Counter(d for d,h in E)
kd=collections.Counter(h for h,r,t,s in T if r=='DRUG_EFFICACY_DISEASE')
print('strict new DED',len(E),dict(c),'clean',len(clean))
print('new-DED drugs with 0 DED in K50k (no efficacy known before):',sum(1 for d in dd if kd[d]==0),'of',len(dd),'edges',sum(n for d,n in dd.items() if kd[d]==0))
json.dump(clean,open(DL+'/../ded_strict_clean.json','w'))
# Disease gene: sibling diseases (subtypes) — check new DG edges where a disease sharing name stem has same gene in K50k
dis=[n for n in rich if typ(n)=='dis']
E2=[tuple(e) for e in NS['DISEASE_GENE']['strict_post2020']]
dg_train=collections.defaultdict(set)
for h,r,t,s in T:
    if r=='DISEASE_GENE' and s=='train': dg_train[t].add(h)
print('DG new where gene already has some disease in train:',sum(1 for h,g in E2 if dg_train[g]),'/',len(E2), '| gene has no DG edge at all in train:',sum(1 for h,g in E2 if not dg_train[g]))
