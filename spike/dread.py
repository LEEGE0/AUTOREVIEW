import pickle,collections,numpy as np,io,contextlib,time
with contextlib.redirect_stdout(io.StringIO()):
    import doorpick as dp, doorpick2 as d2
from doorpick import X,LIB,KEYS,ROT,match,verify
PR={(r[0],r[1]):r[7] for r in pickle.load(open('res/dcls_all.pkl','rb'))}
DK=set()
for n,A,parts in X:
    for q in parts:
        if PR[(n,q['pi'])]>=0.5: DK.add(dp.key(q))
DKI=[i for i,k in enumerate(KEYS) if k in DK]
# inner-hole diameter whitelist from door shapes
def inner(q):
    H=q['H']; e=np.minimum.reduce([H[:,0],q['w']-H[:,0],H[:,1],q['h']-H[:,1]]); return e>60
def work(i):
    n,A,parts=X[i]; A=A.astype(float); out=[]
    if len(A)<6: return n,out
    ac=collections.Counter(round(float(v),1) for v in A[:,2])
    WL=collections.Counter()
    for ki in DKI:
        e=LIB[KEYS[ki]]
        if n in e['docs']: continue
        for d in e['q']['H'][inner(e['q']),2]: WL[round(float(d),1)]+=1
    for ki in DKI:
        e=LIB[KEYS[ki]]
        if e['docs']=={n}: continue
        q=e['q']; nh=len(q['H']); need=max(6,0.4*nh)
        if sum(min(c,ac.get(d,0)) for d,c in e['dc'].items())<need: continue
        Pc=q['H'].astype(float); c,ri,t=match(Pc,A)
        if c<need: continue
        v=verify(Pc,A,ri,t)
        if v<need: continue
        R=ROT[ri]; r=d2.rect(q,ri,t)
        ins=A[(A[:,0]>=r[0])&(A[:,0]<=r[2])&(A[:,1]>=r[1])&(A[:,1]<=r[3])]
        loc=(ins[:,:2]-np.array(t))@R   # inverse rotation
        ee=np.minimum.reduce([loc[:,0],q['w']-loc[:,0],loc[:,1],q['h']-loc[:,1]]) if len(ins) else np.array([])
        keep=(ee>60)&np.array([WL.get(round(float(d),1),0)>=5 for d in ins[:,2]],bool) if len(ins) else np.zeros(0,bool)
        newH=np.concatenate([Pc[~inner(q)],np.c_[loc[keep],ins[keep,2]]]) if len(ins) else Pc[~inner(q)]
        out.append((ki,v,nh,ri,(float(t[0]),float(t[1])),r,newH.astype(np.float32)))
    return n,out
if __name__=='__main__':
    from multiprocessing import Pool
    print('door shapes',len(DKI),flush=True); t0=time.time(); R={}
    with Pool(3) as p:
        for j,(n,o) in enumerate(p.imap_unordered(work,range(len(X)),chunksize=1)):
            R[n]=o
            if j%40==0: print(j,round(time.time()-t0),len(o),flush=True)
    pickle.dump(R,open('res/dread.pkl','wb')); print('done',flush=True)
