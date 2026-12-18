import pickle,collections,numpy as np,sys,time
sys.path.insert(0,'/tmp/full'); import door
from door import D,ROT
def build(n):
    C,fr=door.refcircles(n); Rf=[f for f,k,v in fr if k=='R']
    m=np.zeros(len(C),bool)
    for f in Rf: m|=(C[:,0]>=f[0])&(C[:,0]<=f[2])&(C[:,1]>=f[1])&(C[:,1]<=f[3])
    m&=~door.PM[id(C)]; A=C[m].copy(); A[:,2]*=2; A=A[~np.isin(np.round(A[:,2],1),(0.5,0.8,1.5,2.0))]
    parts=[]
    for pi,p in enumerate(D[n]['parts']):
        if not p.get('bb') or p['L']<500 or p['W']<250: continue
        bb=p['bb']; mm=(C[:,0]>=bb[0]-1)&(C[:,0]<=bb[2]+1)&(C[:,1]>=bb[1]-1)&(C[:,1]<=bb[3]+1); Pc=C[mm].copy(); Pc[:,2]*=2
        Pc=Pc[~np.isin(np.round(Pc[:,2],1),(0.5,1.5,2.0))]
        if len(Pc)<6 or len(Pc)>400: continue
        Pc[:,0]-=bb[0]; Pc[:,1]-=bb[1]
        parts.append(dict(doc=n,pi=pi,pn=p.get('pn'),t=p['t'],w=bb[2]-bb[0],h=bb[3]-bb[1],H=Pc.astype(np.float32)))
    return n,A.astype(np.float32),parts
if __name__=='__main__':
    from multiprocessing import Pool
    with Pool(3) as p: X=list(p.imap_unordered(build,sorted(D),chunksize=2))
    pickle.dump(X,open('res/doorlib.pkl','wb'))
    print('docs',len(X),'parts',sum(len(x[2]) for x in X),'view circles median',np.median([len(x[1]) for x in X]))
    n,A,parts=X[5]; t0=time.time()
    for q in X[6][2][:30]: door.match(q['H'].astype(float),A.astype(float))
    print('sec per match',(time.time()-t0)/30)
