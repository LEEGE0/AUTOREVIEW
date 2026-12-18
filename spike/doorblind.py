import pickle,collections,numpy as np,sys
sys.path.insert(0,'/tmp/full'); import src,door
from door import D,ROT
ORA=collections.defaultdict(list)
for x in pickle.load(open('res/doorloc.pkl','rb')): ORA[x[0]].append(x)
def cov(S,pos,lo,hi):
    m=np.abs(S[:,0]-pos)<=0.6
    if not m.any(): return 0
    seg=sorted(zip(np.clip(S[m,1],lo,hi),np.clip(S[m,2],lo,hi))); tot=0; cur=lo
    for l,h in seg:
        if h>cur: tot+=h-max(l,cur); cur=h
    return tot/(hi-lo)
def pairs(A):
    A=A[(A[:,2]-A[:,1])>=120]; key=collections.defaultdict(set); out=[]
    for p,lo,hi in A: key[(round(lo),round(hi))].add(round(p,1))
    for (lo,hi),ps in key.items():
        ps=sorted(ps)
        if len(ps)>12: continue
        for i in range(len(ps)):
            for j in range(i+1,len(ps)):
                if ps[j]-ps[i]>=200: out.append((ps[i],ps[j],lo,hi))
    return np.array(out,float).reshape(-1,4)
def cands(B,lo,hi,a,b):
    """positions of B-lines in [lo,hi] whose union covers >=50% of [a,b]"""
    m=(B[:,0]>=lo)&(B[:,0]<=hi)&(B[:,2]>a)&(B[:,1]<b); S=B[m]; out=[]
    for p in np.unique(np.round(S[:,0],1)):
        if cov(S,p,a,b)>=0.5: out.append(p)
    return out
def rects(H,V):
    out=set()
    for A,B,swap in ((V,H,False),(H,V,True)):
        for p0,p1,lo,hi in pairs(A):
            for q0 in cands(B,lo-150,lo+1,p0,p1):
                for q1 in cands(B,hi-1,hi+150,p0,p1):
                    r=(p0,q0,p1,q1) if not swap else (q0,p0,q1,p1)
                    out.add(tuple(round(v) for v in r))
    return sorted(out)[:3000]
def work(n):
    C,fr=door.refcircles(n); Rf=[f for f,k,v in fr if k=='R']
    if not Rf: return n,[],[]
    P=pickle.load(open('prim/%s.pkl'%n,'rb')); L=np.array([p[1:5] for p in P if p[0]=='L'],float).reshape(-1,4)
    mx=(L[:,0]+L[:,2])/2; my=(L[:,1]+L[:,3])/2; m=np.zeros(len(L),bool)
    for f in Rf: m|=(mx>=f[0])&(mx<=f[2])&(my>=f[1])&(my<=f[3])
    L=L[m]; dx=np.abs(L[:,0]-L[:,2]); dy=np.abs(L[:,1]-L[:,3])
    H=L[(dy<0.01)&(dx>=5)]; V=L[(dx<0.01)&(dy>=5)]
    H=np.c_[H[:,1],np.minimum(H[:,0],H[:,2]),np.maximum(H[:,0],H[:,2])]; V=np.c_[V[:,0],np.minimum(V[:,1],V[:,3]),np.maximum(V[:,1],V[:,3])]
    mc=np.zeros(len(C),bool)
    for f in Rf: mc|=(C[:,0]>=f[0])&(C[:,0]<=f[2])&(C[:,1]>=f[1])&(C[:,1]<=f[3])
    A=C[mc].copy(); A[:,2]*=2; A=A[~np.isin(np.round(A[:,2],1),(0.5,0.8,1.5,2.0))]
    RS=[]
    for r in rects(H,V):
        ins=A[(A[:,0]>=r[0])&(A[:,0]<=r[2])&(A[:,1]>=r[1])&(A[:,1]<=r[3])]
        if not 4<=len(ins)<=400: continue
        RS.append((r,[(float(a[0]-r[0]),float(a[1]-r[1]),round(float(a[2]),1)) for a in ins]))
    # real big parts of this drawing with their non-mark holes
    parts=[]
    for pi,p in enumerate(D[n]['parts']):
        if not p.get('bb') or p['L']<250 or p['W']<250: continue
        bb=p['bb']; mm=(C[:,0]>=bb[0]-1)&(C[:,0]<=bb[2]+1)&(C[:,1]>=bb[1]-1)&(C[:,1]<=bb[3]+1); Pc=C[mm].copy(); Pc[:,2]*=2
        Pc=Pc[~np.isin(np.round(Pc[:,2],1),(0.5,1.5,2.0))]
        parts.append((pi,p['t'],p.get('pn'),bb[2]-bb[0],bb[3]-bb[1],[(float(a[0]-bb[0]),float(a[1]-bb[1]),round(float(a[2]),1)) for a in Pc]))
    return n,RS,parts
if __name__=='__main__':
    from multiprocessing import Pool
    with Pool(2) as p: X=list(p.imap_unordered(work,sorted(D),chunksize=2))
    pickle.dump(X,open('res/doorblind.pkl','wb'))
    nr=sum(len(x[1]) for x in X); print('drawings',len(X),'rects',nr,'per drawing median',np.median([len(x[1]) for x in X]))
    # oracle recall: mapped rect of oracle part found among rects?
    found=collections.Counter(); tot=collections.Counter()
    R={x[0]:set(r for r,_ in x[1]) for x in X}
    for n,xs in ORA.items():
        for x in xs:
            r=tuple(round(v) for v in x[4]); tot[x[2]]+=1
            found[x[2]]+=any(all(abs(a-b)<=1.5 for a,b in zip(r,q)) for q in R.get(n,()))
    for t in sorted(tot): print('t',t,'oracle parts',tot[t],'rect found',found[t])
