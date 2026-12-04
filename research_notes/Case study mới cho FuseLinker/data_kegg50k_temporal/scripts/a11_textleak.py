import sys,os,collections,json,re
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from kg import *
rich=json.load(open(K+'fp_names_rich.json'))
NS=json.load(open(DL+'/../new_edge_sets.json'))
def sym(g): return rich[g]['name'].split(' (')[0]
def mention(text,term):
    return bool(term) and len(term)>=3 and re.search(r'(?<![A-Za-z0-9])'+re.escape(term)+r'(?![A-Za-z0-9])',text,re.I) is not None
for r,(a,b) in [('DISEASE_GENE',('h','g')),('DRUG_TARGET_GENE',('d','g')),('DRUG_EFFICACY_DISEASE',('d','h')),('NETWORK_GENE',('n','g'))]:
    E=NS[r]['strict_post2020']; n=0; ex=[]
    for h,t in E:
        ph=rich[h]['profile']; pt=rich[t]['profile']
        if b=='g': hit=mention(ph,sym(t))
        else: hit=mention(ph,rich[t]['name']) or mention(pt,rich[h]['name'])
        if hit: n+=1; ex.append((h,rich[h]['name'][:40],t,rich[t]['name'][:30]))
    print(r,'strict-new',len(E),'head profile names the tail:',n,ex[:4])
# same check on K50k test for reference
T=load_k(); c=collections.Counter()
for h,r,t,s in T:
    if s!='test' or r not in ('DISEASE_GENE','DRUG_TARGET_GENE','NETWORK_GENE'): continue
    c[r]+=mention(rich[h]['profile'],sym(t)); c[r+'_n']+=1
print('K50k test reference',dict(c))
