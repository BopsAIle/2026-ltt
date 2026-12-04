import csv,sys,re,collections
csv.field_size_limit(10**9)
D='downloads/dbcls/'
K='/home/anhlq/Documents/2026-ltt/FuseLinker2026/fuselinker/kegg50k/'
nodes=set()
for s in ['train','valid','test']:
    for l in open(K+s+'.txt'):
        h,r,t=l.rstrip('\n').split('\t'); nodes|={h,t}
kd=sorted(n for n in nodes if re.match(r'D\d{5}$',n)); kh=sorted(n for n in nodes if re.match(r'H\d{5}$',n))
for tag,fd,fh in [('2017',D+'20171215/kegg_medicus_drug_en_x/kegg_medicus_drug_en.csv',D+'20171215/kegg_medicus_disease_en_x/kegg_medicus_disease_en.csv'),
                  ('2020',D+'20200804/kegg_medicus_drug_en.csv_x/kegg_medicus_drug_en.csv',D+'20200804/kegg_medicus_disease_en.csv_x/kegg_medicus_disease_en.csv')]:
    dr=[r[0] for r in csv.reader(open(fd,encoding='latin1')) if re.match(r'D\d{5}$',r[0])]
    ds=[r[0] for r in csv.reader(open(fh,encoding='latin1')) if re.match(r'H\d{5}$',r[0])]
    sd=set(dr); sh=set(ds)
    print(tag,'drugs',len(sd),'max',max(sd),'| kegg50k drugs missing:',len(set(kd)-sd),sorted(set(kd)-sd)[:10])
    print(tag,'dis',len(sh),'max',max(sh),'| kegg50k dis missing:',len(set(kh)-sh),sorted(set(kh)-sh)[:10])
# current
cur=[l.split('\t')[0] for l in open('downloads/list_drug.tsv')]
print('current drugs',len(cur), 'kegg50k drugs not in current', len(set(kd)-set(cur)))
print('kegg50k drugs > D11095?', [d for d in kd if d>'D11095'], 'D ids between D10000-D11095 in kegg50k:', sum(d>='D10000' for d in kd))
print('kegg50k diseases >H02000', [h for h in kh if h>'H02000'][-10:])
