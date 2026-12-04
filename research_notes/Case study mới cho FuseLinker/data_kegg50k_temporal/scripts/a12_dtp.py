import sys,os,collections,json,re,glob
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from kg import *
T=load_k(); nodes=set(x[0] for x in T)|set(x[2] for x in T)
E={(h,t) for h,r,t,s in T if r=='DRUG_TARGET_PATHWAY'}
dtp=set(); seen=set()
for f in sorted(glob.glob(DL+'/drug_flat/chunk_*.flat')):
    ent=flat_entries(f)
    for d,e in ent.items():
        seen.add(d)
        for l in e.get('PATHWAY',[]):   # TARGET's PATHWAY subfield (indented key) and drug-level PATHWAY
            m=re.match(r'\s*(hsa\d{5})',l)
            if m: dtp.add((d,m.group(1)))
kd={h for h,t in E}
print('drug entries parsed',len(seen),'of',len({h for h,r,t,s in T if typ(h)=='drug'}))
Es={(h,t) for h,t in E if h in seen}
cur={(d,p) for d,p in dtp if p in nodes}
print('K50k DTP (parsed drugs)',len(Es),'recall in current',round(len(Es&cur)/len(Es),3),'| current DTP among K50k nodes',len(cur),'| not in K50k',len(cur-Es))
# are new DTP explained by new/changed DTG (target-gene in pathway)?
json.dump(sorted(cur-Es),open(DL+'/../dtp_new_undated.json','w'))
