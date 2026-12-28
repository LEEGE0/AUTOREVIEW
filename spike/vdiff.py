# list what changed between two versions of one drawing: python3 vdiff.py <old id> <new id>
import sys,pickle,collections
from scipy.spatial import cKDTree
import numpy as np
R=lambda v:round(v,1)
def norm(q):
    if q[0]=='L':
        p=sorted([(R(q[1]),R(q[2])),(R(q[3]),R(q[4]))]); return ('L',)+p[0]+p[1]
    if q[0]=='C': return ('C',R(q[1]),R(q[2]),R(q[3]))
    return ('A',R(q[1]),R(q[2]),R(q[3]),round(q[4],2)%6.28,round(q[5],2)%6.28)
def near(x,y):
    if x[0]!=y[0] : return False
    return all(abs(p-q)<.25 for p,q in zip(x[1:],y[1:]))
def sub(X,Y): # items of X without a counterpart in Y (tolerance for rounding)
    c=collections.Counter(Y); r=[]
    for q in X:
        if c[q]>0: c[q]-=1
        else: r.append(q)
    left=[q for q,n in c.items() for _ in range(n)]
    ix=collections.defaultdict(list)
    for q in left: ix[(q[0],round(q[1]/5),round(q[2]/5))].append(q)
    out=[]
    for q in r:
        hit=None
        for i in(-1,0,1):
            for j in(-1,0,1):
                for z in ix[(q[0],round(q[1]/5)+i,round(q[2]/5)+j)]:
                    if near(q,z): hit=((q[0],round(q[1]/5)+i,round(q[2]/5)+j),z)
        if hit: ix[hit[0]].remove(hit[1])
        else: out.append(q)
    return out
def load(n):
    P=[norm(q) for q in pickle.load(open('prim/%s.pkl'%n,'rb'))]; G,T,D=pickle.load(open('out/%s.pkl'%n,'rb')); return P,[(t[2],R(t[0]),R(t[1]),t[3]) for t in T],[(d[0],d[5])+tuple(R(v) for v in d[1:5]) for d in D]
def cen(q): return ((q[1]+q[3])/2,(q[2]+q[4])/2) if q[0]=='L' else (q[1],q[2])
def diff(a,b):
    A,B=load(a),load(b); d=sub(A[0],B[0]); n=sub(B[0],A[0]); 
    td=list((collections.Counter(A[1])-collections.Counter(B[1])).elements()); tn=list((collections.Counter(B[1])-collections.Counter(A[1])).elements())
    dd=list((collections.Counter(A[2])-collections.Counter(B[2])).elements()); dn=list((collections.Counter(B[2])-collections.Counter(A[2])).elements())
    return d,n,td,tn,dd,dn
def groups(d,n,gap=150):
    I=[(-1,q) for q in d]+[(1,q) for q in n]
    if not I: return []
    P=np.array([cen(q) for _,q in I]); par=list(range(len(I)))
    def f(i):
        while par[i]!=i: par[i]=par[par[i]]; i=par[i]
        return i
    for i,j in cKDTree(P).query_pairs(gap): par[f(i)]=f(j)
    g=collections.defaultdict(list)
    for i in range(len(I)): g[f(i)].append(i)
    return [[I[i] for i in v] for v in g.values()]
def unshift(d,n,tol=.3,minv=6,R=2600):
    "remove items that only moved: vote the common translation among leftover items, biggest first"
    moved=[]
    while d and n:
        votes=collections.Counter(); key=lambda q:(q[0],round(q[3]-q[1],1),round(q[4]-q[2],1)) if q[0]=='L' else (q[0],q[3])
        ix=collections.defaultdict(list)
        for q in n: ix[key(q)].append(q)
        for q in d:
            for z in ix.get(key(q),[])[:400]:
                s=(z[1]-q[1],z[2]-q[2])
                if abs(s[0])<R and abs(s[1])<R: votes[(round(s[0]),round(s[1]))]+=1
        if not votes: break
        (sx,sy),c=votes.most_common(1)[0]
        if c<minv: break
        # exact shift
        ex=[(z[1]-q[1],z[2]-q[2]) for q in d for z in ix.get(key(q),[])[:400] if abs(z[1]-q[1]-sx)<1 and abs(z[2]-q[2]-sy)<1]; sx,sy=np.median(ex,0)
        mv=lambda q:(q[0],R1(q[1]+sx),R1(q[2]+sy))+((R1(q[3]+sx),R1(q[4]+sy)) if q[0]=='L' else tuple(q[3:]))
        D2=[mv(q) for q in d]; back={}
        for q,m in zip(d,D2): back.setdefault(m,[]).append(q)
        rest=sub(D2,n); n2=sub(n,D2); d2=[back[m].pop() for m in rest]
        if len(d2)==len(d): break
        moved.append((round(float(sx),1),round(float(sy),1),len(d)-len(d2))); d,n=d2,n2
    return d,n,moved
R1=lambda v:round(float(v),1)
if __name__=='__main__':
    a,b=sys.argv[1:3]; d,n,td,tn,dd,dn=diff(a,b); print('gone',len(d),'new',len(n),'text',len(td),len(tn),'dim',len(dd),len(dn))
    for t in td: print('T-',t)
    for t in tn: print('T+',t)
    for t in dd: print('D-',t)
    for t in dn: print('D+',t)
    for g in sorted(groups(d,n),key=lambda g:-len(g)):
        P=np.array([cen(q) for _,q in g]); print('G',len(g),'gone',sum(s<0 for s,_ in g),'new',sum(s>0 for s,_ in g),'bb',P.min(0).round(),P.max(0).round(),collections.Counter((s,q[0]) for s,q in g))
