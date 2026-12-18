import pickle,collections,numpy as np
V=pickle.load(open('/tmp/full/res/dev.pkl','rb')); docs=sorted(V)
pc=collections.Counter(); ac=collections.Counter()
PT={n:sum((c for c in V[n]['pb'].values()),collections.Counter()) for n in docs}
for n in docs:
    for k in PT[n]: pc[k]+=1
    for k in V[n]['asm']: ac[k]+=1
P=[k for k,v in pc.items() if v>=15]; Q=[k for k,v in ac.items() if v>=15]
MP=np.array([[PT[n].get(k,0) for k in P] for n in docs],float); MQ=np.array([[V[n]['asm'].get(k,0) for k in Q] for n in docs],float)
print(MP.shape,MQ.shape)
res=[]
for i,p in enumerate(P):
    a=MP[:,i]; best=None
    for r in (1,2,3,4,6,8,0.5):
        eq=(np.abs(MQ*r-a[:,None])<1e-9); either=(MQ>0)|(a[:,None]>0); both=(MQ>0)&(a[:,None]>0)
        sc=(eq&either).sum(0)/np.maximum(either.sum(0),1); nb=both.sum(0)
        sc=np.where(nb>=10,sc,0); j=int(sc.argmax())
        if best is None or sc[j]>best[0]: best=(float(sc[j]),Q[j],r,int(nb[j]))
    # varying count requirement
    res.append((p,)+best+(len(set(a[a>0])),))
res.sort(key=lambda x:-x[1]); pickle.dump(res,open('/tmp/full/res/assoc.pkl','wb'))
print('strong (>=0.8):',sum(1 for r in res if r[1]>=0.8),'>=0.6:',sum(1 for r in res if r[1]>=0.6),'of',len(res))
for r in res[:40]: print(r)
