import sys,os,collections
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from kg import *
T=load_k(); nodes=set(x[0] for x in T)|set(x[2] for x in T)
byrel=collections.defaultdict(set)
for h,r,t,s in T: byrel[r].add((h,t))
allpairs=set((h,t) for h,r,t,s in T)
S=current_sources()
print('%-34s %7s %7s %7s %8s %8s'%('source','K50k','recall','curInK','newInK','newBoth'))
for k,v in S.items():
    r=k.split('|')[0]; E=byrel[r]
    rec=len(E&v)/len(E)
    vin={(a,b) for a,b in v if a in nodes and b in nodes}
    new=vin-E
    print('%-34s %7d %7.3f %7d %8d %8s'%(k,len(E),rec,len(vin),len(new),''))
