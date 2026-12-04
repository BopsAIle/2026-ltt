import sys,os,collections,re
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from kg import *
from kg import _rows
T=load_k(); nodes=set(x[0] for x in T)|set(x[2] for x in T)
E={(h,t) for h,r,t,s in T if r=='DRUG_TARGET_GENE'}
# 2017 bracket sizes
br={}
for r in _rows(DL+'/dbcls/20171215/kegg_medicus_drug_en_x/kegg_medicus_drug_en.csv'):
    for m in re.findall(r'\[HSA:([\d ]+)\]',r['Target']):
        ids=m.split()
        for g in ids: br[(r['D number'],'HSA:'+g)]=len(ids)
S17=snapshot('2017');S20=snapshot('2020')
st={(a,b) for a,b in S17['DRUG_TARGET_GENE']&S20['DRUG_TARGET_GENE'] if a in nodes and b in nodes}
om=st-E; kept=st&E
f=lambda X:collections.Counter(min(br.get(e,0),6) for e in X)
print('bracket size dist omitted',sorted(f(om).items())); print('kept',sorted(f(kept).items()))
# per drug: omitted edges concentrated?
pd=collections.Counter(d for d,g in om); print('drugs with omissions',len(pd),'top',pd.most_common(5))
kd=collections.Counter(d for d,g in E); 
print('drugs with all their stable targets omitted', sum(1 for d in pd if not any(x[0]==d for x in kept)))
# genes
pg=collections.Counter(g for d,g in om); print('top genes omitted',pg.most_common(8))
# K50k DTG edges not in 2020: bracket sizes in 2017
gone=E-S20['DRUG_TARGET_GENE']; print('K50k DTG not in 2020',len(gone),'in2017',len(gone&S17['DRUG_TARGET_GENE']),sorted(f(gone).items()))
import random; random.seed(0)
names={}
for l in open(DL+'/list_drug.tsv'): a,b=l.rstrip('\n').split('\t',1); names[a]=b[:40]
T20={}
for r in _rows(DL+'/dbcls/20200804/kegg_medicus_drug_en.csv_x/kegg_medicus_drug_en.csv'): T20[r['D number']]=r['Target'].replace('\n',' | ')
cur=current_sources()['DRUG_TARGET_GENE']
print('K50k DTG gone: in current?',len(gone&cur))
for d,g in random.sample(sorted(gone-S17['DRUG_TARGET_GENE']),6): print('GONE',d,names.get(d),g,'| 2020 target:',T20.get(d,'')[:200])
for d,g in random.sample(sorted(om),5): print('OMIT',d,names.get(d),g,'| K50k targets:',sorted(x[1] for x in E if x[0]==d)[:8],'| 2020:',T20.get(d,'')[:200])
