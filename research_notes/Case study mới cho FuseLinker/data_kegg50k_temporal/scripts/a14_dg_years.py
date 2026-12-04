# publication year of KEGG's reference for each strict-new DISEASE_GENE edge (via (TAG) links in current disease flat file)
import sys,os,collections,json,re
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from kg import *
NS=json.load(open(DL+'/../new_edge_sets.json'))
ent={};cur=None
for l in open(FLAT+'disease.txt',encoding='utf-8',errors='replace'):
    if l.startswith('ENTRY'): cur=l.split()[1]; ent[cur]={'genes':[],'refs':[]}; field=None; continue
    if l.startswith('///'): cur=None; continue
    if cur is None: continue
    key=l[:12].strip()
    if l[0]!=' ' and key: field=key
    if field=='GENE': ent[cur]['genes'].append(l[12:])
    if l.startswith('REFERENCE'): ent[cur]['refs'].append({'tags':re.findall(r'\(([^)]+)\)',l[12:]),'year':None})
    if l.startswith('  JOURNAL') and ent[cur]['refs']:
        m=re.search(r'\((\d{4})\)',l); 
        if m and ent[cur]['refs'][-1]['year'] is None: ent[cur]['refs'][-1]['year']=int(m.group(1))
yrs=[]; dated=[]; c=collections.Counter()
for h,g in NS['DISEASE_GENE']['strict_post2020']:
    e=ent.get(h); gid=g.split(':')[1]
    if not e: c['no_entry']+=1; continue
    tags=set()
    for gl in e['genes']:
        if re.search(r'HSA:[\d ]*\b'+gid+r'\b',gl): tags|=set(re.findall(r'^\s*\(([^)]+)\)',gl)) or set()
    ys=[r['year'] for r in e['refs'] if r['year'] and any(t2 in tags for tg in r['tags'] for t2 in [x.strip() for x in tg.split(',')])]
    if not tags: c['gene_untagged']+=1; continue
    if not ys: c['tag_no_ref']+=1; continue
    y=min(ys); yrs.append(y); c["dated"]+=1; dated.append((h,g,y))
print(dict(c)); yc=collections.Counter(yrs)
print('earliest-reference year distribution:',sorted(yc.items()))
print('dated edges with earliest ref >=2019:',sum(y>=2019 for y in yrs),'/',len(yrs))
json.dump(dated,open(DL+"/../dg_strict_dated.json","w"))
