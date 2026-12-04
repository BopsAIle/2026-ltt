import sys,collections,re
B=sys.argv[1]; K='/home/anhlq/Documents/2026-ltt/FuseLinker2026/fuselinker/kegg50k/'
T=[]
for s in ['train','valid','test']:
    for l in open(K+s+'.txt'):
        h,r,t=l.rstrip('\n').split('\t'); T.append((h,r,t,s))
nodes=set([x[0] for x in T]+[x[2] for x in T])
def typ(n):
    if n.startswith('HSA:'): return 'gene'
    if n.startswith('hsa'): return 'path'
    return {'D':'drug','H':'dis','N':'net'}.get(n[0],'?')
c=collections.Counter(typ(n) for n in nodes); print(c)
for t in ['drug','dis','net','path']:
    ids=sorted(n for n in nodes if typ(n)==t); print(t, ids[:2], ids[-3:])
g=sorted((int(n[4:]) for n in nodes if typ(n)=='gene')); print('gene max',g[-5:])
rc=collections.Counter((r,typ(h),typ(t)) for h,r,t,s in T); print(rc)
