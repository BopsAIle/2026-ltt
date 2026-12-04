import sys,os,collections,json,re,csv
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from kg import *
from kg import _rows
T=load_k(); nodes=set(x[0] for x in T)|set(x[2] for x in T)
C=current_sources()
d20={r['D number'] for r in _rows(DL+'/dbcls/20200804/kegg_medicus_drug_en.csv_x/kegg_medicus_drug_en.csv')}
h20={r['ENTRY'] for r in _rows(DL+'/dbcls/20200804/kegg_medicus_disease_en.csv_x/kegg_medicus_disease_en.csv')}
names={}
for f in ['list_drug.tsv','list_disease.tsv']:
    for l in open(DL+'/'+f): a,b=l.rstrip('\n').split('\t',1); names[a.split(':')[-1]]=b.split(';')[0][:45]
out={}
for label,cond in [('post2020 (not in 2020 snapshot)',lambda d: d not in d20),('in 2020 snapshot but not in K50k',lambda d: d in d20)]:
    dtg=collections.defaultdict(set); ded=collections.defaultdict(set)
    for d,g in C['DRUG_TARGET_GENE']:
        if d not in nodes and cond(d) and g in nodes: dtg[d].add(g)
    for d,h in C['DRUG_EFFICACY_DISEASE']:
        if d not in nodes and cond(d) and h in nodes: ded[d].add(h)
    both=set(dtg)&set(ded)
    print(label,'| drugs with >=1 target in K50k genes:',len(dtg),'edges',sum(map(len,dtg.values())),'| with >=1 DED to K50k disease:',len(ded),'edges',sum(map(len,ded.values())),'| both:',len(both))
    out[label]={'dtg':{k:sorted(v) for k,v in dtg.items()},'ded':{k:sorted(v) for k,v in ded.items()}}
    if label.startswith('post'):
        ex=sorted(both,key=lambda d:-(len(dtg[d])+len(ded[d])))[:8]
        for d in ex: print('   ',d,names.get(d),'targets',len(dtg[d]),'diseases',len(ded[d]),sorted(ded[d])[:4])
# new diseases
dg=collections.defaultdict(set); dd=collections.defaultdict(set)
for h,g in C['DISEASE_GENE']:
    if h not in nodes and h not in h20 and g in nodes: dg[h].add(g)
for d,h in C['DRUG_EFFICACY_DISEASE']:
    if h not in nodes and h not in h20 and d in nodes: dd[h].add(d)
print('post2020 new diseases with genes in K50k:',len(dg),'edges',sum(map(len,dg.values())),'| with drugs in K50k:',len(dd),'edges',sum(map(len,dd.values())))
dg2=collections.defaultdict(set)
for h,g in C['DISEASE_GENE']:
    if h not in nodes and h in h20 and g in nodes: dg2[h].add(g)
print('diseases in 2020 but not K50k, with genes in K50k:',len(dg2))
json.dump(out,open(DL+'/../new_drugs.json','w'))
