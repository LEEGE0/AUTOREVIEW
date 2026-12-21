import pickle,collections,numpy as np,io,contextlib
from door import D
picks=pickle.load(open('res/doorpick3.pkl','rb')); pr=pickle.load(open('res/doorpick5.pkl','rb'))
by=collections.defaultdict(list)
for p,s in zip(picks,pr):
    if s>=0.5: by[p['doc']].append((p,float(s)))
out=[]
for n,ps in by.items():
    P=pickle.load(open('prim/%s.pkl'%n,'rb')); L=np.array([q[1:5] for q in P if q[0]=='L'],float).reshape(-1,4); mx=(L[:,0]+L[:,2])/2; my=(L[:,1]+L[:,3])/2
    for p,s in ps:
        x0,y0,x1,y1=p['r']; m=120
        ring=((mx>=x0-m)&(mx<=x1+m)&(my>=y0-m)&(my<=y1+m))&~((mx>=x0-8)&(mx<=x1+8)&(my>=y0-8)&(my<=y1+8))
        out.append((int(ring.sum()),n,p,s))
pickle.dump(out,open('res/alone.pkl','wb'))
a=[o for o in out if o[0]<=3]; print('confident picks',len(out),'standalone(ring<=3 lines)',len(a),'correct',sum(o[2]['ok'] for o in a),'| in-view',len(out)-len(a),'correct',sum(o[2]['ok'] for o in out if o[0]>3))
print('docs with standalone',len({o[1] for o in a})); print(collections.Counter(o[2]['t'] for o in a), collections.Counter(o[2]['pn'] is None for o in a))
print(collections.Counter(D[o[1]]['meta']['name'] for o in a).most_common(8))
