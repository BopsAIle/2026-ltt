# shared loaders (run with python -I from scripts dir via sys.path insert)
import re,collections,os
K='/home/anhlq/Documents/2026-ltt/FuseLinker2026/fuselinker/kegg50k/'
FLAT='/home/anhlq/Documents/2026-ltt/fuselinker_plus/raw/kegg/flat/'
DL=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','downloads')
def load_k():
    T=[]
    for s in ['train','valid','test']:
        for l in open(K+s+'.txt'):
            h,r,t=l.rstrip('\n').split('\t'); T.append((h,r,t,s))
    return T
def typ(n):
    if n.startswith('HSA:'): return 'gene'
    if n.startswith('hsa'): return 'path'
    return {'D':'drug','H':'dis','N':'net'}.get(n[0],'?')
def norm(x):
    p,i=x.split(':',1)
    if p=='hsa': return 'HSA:'+i
    if p=='path': return i
    return i  # dr:, ds:, ne:
def link(name):
    out=set()
    for l in open(os.path.join(DL,'link',name)):
        if not l.strip(): continue
        a,b=l.rstrip('\n').split('\t'); out.add((norm(a),norm(b)))
    return out
def flat_entries(path):
    ent={};cur=None;field=None
    for l in open(path,encoding='utf-8',errors='replace'):
        if l.startswith('///'): cur=None; continue
        if l.startswith('ENTRY'): cur=l.split()[1]; ent[cur]=collections.defaultdict(list); field='ENTRY'; continue
        if cur is None: continue
        if l[:12].strip() and not l.startswith(' '): field=l[:12].strip()
        elif l.startswith('  ') and l[:12].strip(): field=l[:12].strip()
        ent[cur][field].append(l[12:].rstrip('\n'))
    return ent
def current_sources():
    S={}
    S['DRUG_TARGET_GENE']=link('drug_hsa.tsv') if False else {(b,a) for a,b in link('drug_hsa.tsv')}  # drug_hsa: hsa\tdr
    pd={(a,b.replace('map','hsa')) for a,b in link('pathway_drug.tsv')}
    S['DRUG_TARGET_PATHWAY|link_map']=pd
    S['DISEASE_GENE']={(b,a) for a,b in link('disease_hsa.tsv')}
    S['DISEASE_PATHWAY|link']=link('pathway_disease.tsv')
    S['DRUG_EFFICACY_DISEASE']=link('disease_drug.tsv')
    S['NETWORK_GENE']=link('hsa_network.tsv')
    S['NETWORK_PATHWAY']=link('pathway_network.tsv')
    S['PATHWAY_GENE']={(b,a) for a,b in link('pathway_hsa.tsv')}
    dis=flat_entries(FLAT+'disease.txt'); net=flat_entries(FLAT+'network.txt')
    dp=set()
    for h,e in dis.items():
        for f in ('DIS_PATHWAY','PATHWAY'):
            for l in e.get(f,[]):
                m=re.match(r'\s*(hsa\d{5})',l)
                if m: dp.add((h,m.group(1)))
    S['DISEASE_PATHWAY|flat']=dp
    dn=set()
    for n,e in net.items():
        for l in e.get('DISEASE',[]):
            for m in re.findall(r'(H\d{5})',l): dn.add((m,n))
    S['DISEASE_NETWORK|netflat']=dn
    # derived via genes
    pg=collections.defaultdict(set)
    for p,g in S['PATHWAY_GENE']: pg[g].add(p)
    S['DRUG_TARGET_PATHWAY|derived']={(d,p) for d,g in S['DRUG_TARGET_GENE'] for p in pg[g]}
    S['DISEASE_PATHWAY|derived']={(h,p) for h,g in S['DISEASE_GENE'] for p in pg[g]}
    return S

import csv
csv.field_size_limit(10**9)
def _rows(f):
    R=csv.reader(open(f,encoding='latin1')); hdr=next(R)
    for r in R:
        if r and re.match(r'[DHN]\d{5}$',r[0]):
            d={}
            for k,v in zip(hdr,r): d.setdefault(k,v)
            yield d
def hsa_ids(x):
    return [g for m in re.findall(r'\[HSA:([\d ]+)\]',x) for g in m.split()]
def snapshot(tag):
    S=collections.defaultdict(set); d=os.path.join(DL,'dbcls')
    if tag=='2017':
        for r in _rows(d+'/20171215/kegg_medicus_drug_en_x/kegg_medicus_drug_en.csv'):
            for g in hsa_ids(r['Target']): S['DRUG_TARGET_GENE'].add((r['D number'],'HSA:'+g))
            for h in re.findall(r'\[DS:(H\d{5})\]',r['Remark']+r['Disease']): S['DRUG_EFFICACY_DISEASE'].add((r['D number'],h))
        for r in _rows(d+'/20171215/kegg_medicus_disease_en_x/kegg_medicus_disease_en.csv'):
            for g in hsa_ids(r['Gene']): S['DISEASE_GENE'].add((r['H number'],'HSA:'+g))
            for x in re.findall(r'\[DR:(D\d{5})\]',r['Drug']): S['DRUG_EFFICACY_DISEASE'].add((x,r['H number']))
    else:
        for r in _rows(d+'/20200804/kegg_medicus_drug_en.csv_x/kegg_medicus_drug_en.csv'):
            for g in hsa_ids(r['Target']): S['DRUG_TARGET_GENE'].add((r['D number'],'HSA:'+g))
            for h in re.findall(r'\[DS:(H\d{5})\]',r['Disease']): S['DRUG_EFFICACY_DISEASE'].add((r['D number'],h))
        for r in _rows(d+'/20200804/kegg_medicus_disease_en.csv_x/kegg_medicus_disease_en.csv'):
            h=r['ENTRY']
            for g in hsa_ids(r['GENE']): S['DISEASE_GENE'].add((h,'HSA:'+g))
            for x in re.findall(r'\[DR:(D\d{5})\]',r['DRUG']): S['DRUG_EFFICACY_DISEASE'].add((x,h))
            for n in re.findall(r'\b(N\d{5})\b',r['NETWORK']): S['DISEASE_NETWORK'].add((h,n))
        for r in _rows(d+'/20200804/kegg_medicus_network.csv_x/kegg_medicus_network.csv'):
            n=r['entry']
            for h in re.findall(r'(H\d{5})',r['disease']): S['DISEASE_NETWORK'].add((h,n))
            for l in r['gene'].split('\n'):
                m=re.match(r'\s*(\d+)\s',l)
                if m: S['NETWORK_GENE'].add((n,'HSA:'+m.group(1)))
    return S
