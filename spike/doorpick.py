import pickle,collections,numpy as np,sys,time
from door import ROT
X=pickle.load(open('res/doorlib.pkl','rb'))
def key(q): return (q['t'],round(float(q['w'])),round(float(q['h'])),tuple(sorted((int(round(float(a))),int(round(float(b))),round(float(d),1)) for a,b,d in q['H'])))
LIB={}
for n,A,parts in X:
    for q in parts:
        k=key(q); e=LIB.setdefault(k,dict(q=q,docs=set(),dc=collections.Counter(round(float(v),1) for v in q['H'][:,2]))); e['docs'].add(n)
KEYS=list(LIB)
def match(Pc,A):
    best=(0,0,None)
    for ri,R in enumerate(ROT):
        Q=Pc[:,:2]@R.T; T=[]
        for dia in np.unique(np.round(Pc[:,2],1)):
            qi=Q[np.abs(Pc[:,2]-dia)<=0.15]; aj=A[np.abs(A[:,2]-dia)<=0.15][:,:2]
            if len(aj): T.append(np.round(aj[None]-qi[:,None]).reshape(-1,2))
        if not T: continue
        T=np.concatenate(T); u,c=np.unique(T,axis=0,return_counts=True); i=c.argmax()
        if c[i]>best[0]: best=(int(c[i]),ri,u[i])
    return best
def verify(Pc,A,ri,t):
    Q=Pc[:,:2]@ROT[ri].T+t; d=np.abs(Q[:,None]-A[None,:,:2]).max(-1); j=d.argmin(1)
    return int(((d.min(1)<=1.5)&(np.abs(A[j,2]-Pc[:,2])<=0.2)).sum())
def work(i):
    n,A,parts=X[i]; A=A.astype(float); out=[]
    if len(A)<6: return n,out
    ac=collections.Counter(round(float(v),1) for v in A[:,2])
    for ki,k in enumerate(KEYS):
        e=LIB[k]
        if e['docs']=={n}: continue
        nh=len(e['q']['H'])
        if sum(min(c,ac.get(d,0)) for d,c in e['dc'].items())<0.7*nh: continue
        Pc=e['q']['H'].astype(float); c,ri,t=match(Pc,A)
        if c<0.6*nh: continue
        v=verify(Pc,A,ri,t)
        if v>=0.7*nh: out.append((ki,v,nh,ri,(float(t[0]),float(t[1]))))
    return n,out
if __name__=='__main__':
    from multiprocessing import Pool
    print('shapes',len(KEYS),'in 2+ docs',sum(len(e['docs'])>=2 for e in LIB.values()),flush=True); t0=time.time(); R={}
    with Pool(3) as p:
        for j,(n,o) in enumerate(p.imap_unordered(work,range(len(X)),chunksize=1)):
            R[n]=o
            if j%20==0: print(j,round(time.time()-t0),len(o),flush=True)
    pickle.dump((KEYS,R),open('res/doorpick.pkl','wb')); print('done',flush=True)
