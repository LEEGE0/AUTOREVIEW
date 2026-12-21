import pickle,collections,numpy as np,random,io,contextlib,sys
sys.path.insert(0,'/tmp/full'); import door
from door import D,ROT
PR={(r[0],r[1]):r[7] for r in pickle.load(open('res/dcls_all.pkl','rb'))}
SC=[1,3/4,2/3,1/2,1/3,1/4,1/5,1/6,1/8,1/10,1/15,1/20]
def views(n):
    C,fr=door.refcircles(n); A=C[~door.PM[id(C)]].copy(); A[:,2]*=2; return C,A
def best(Pc,A):
    out={}
    for s in SC:
        b=0
        for ri in (0,1,2,3):
            Q=Pc[:,:2]@ROT[ri].T*s; votes=collections.Counter(); 
            for dia in np.unique(np.round(Pc[:,2],1)):
                qi=Q[np.abs(Pc[:,2]-dia)<=0.15]; aj=A[np.abs(A[:,2]-dia*s)<=max(0.15,0.06*dia*s)][:,:2]
                if not len(aj) or len(aj)>4000: continue
                t=np.round((aj[None]-qi[:,None])/1.0).reshape(-1,2)
                u,c=np.unique(t,axis=0,return_counts=True)
                for k,cc in zip(map(tuple,u),c): votes[k]+=cc
            if votes: b=max(b,votes.most_common(1)[0][1])
        out[s]=b/len(Pc)
    return out
def job(args):
    n,m=args; C,A=views(n); C2,A2=views(m) if m else (None,None); res=[]
    for pi,p in enumerate(D[n]['parts']):
        if PR.get((n,pi),0)<0.5: continue
        bb=p['bb']; mm=(C[:,0]>=bb[0]-1)&(C[:,0]<=bb[2]+1)&(C[:,1]>=bb[1]-1)&(C[:,1]<=bb[3]+1); Pc=C[mm].copy(); Pc[:,2]*=2
        Pc=Pc[~np.isin(np.round(Pc[:,2],1),(0.5,1.5,2.0))]
        if len(Pc)<8: continue
        res.append((n,pi,best(Pc,A),best(Pc,A2) if m else None))
    return res
if __name__=='__main__':
    from multiprocessing import Pool
    docs=sorted(D); random.seed(5); S=random.sample(docs,60); pairs=[(n,random.choice([m for m in docs if m!=n])) for n in S]
    with Pool(4) as p: R=[r for x in p.imap_unordered(job,pairs,chunksize=1) for r in x]
    pickle.dump(R,open('res/dscale.pkl','wb')); print('doors',len(R))
    for s in SC:
        a=np.array([r[2][s] for r in R]); c=np.array([r[3][s] for r in R]); print('scale %.3f'%s,'own>=0.5: %.1f%%'%(100*(a>=0.5).mean()),'control>=0.5: %.1f%%'%(100*(c>=0.5).mean()),'| own>=0.7: %.1f%%'%(100*(a>=0.7).mean()),'control: %.1f%%'%(100*(c>=0.7).mean()))
    a=np.array([max(v for s,v in r[2].items() if s!=1) for r in R]); c=np.array([max(v for s,v in r[3].items() if s!=1) for r in R]); a1=np.array([r[2][1] for r in R])
    print('any non-1 scale >=0.5: own %.1f%% control %.1f%%'%(100*(a>=0.5).mean(),100*(c>=0.5).mean()),'| scale 1 or other: %.1f%%'%(100*(np.maximum(a,a1)>=0.5).mean()))
