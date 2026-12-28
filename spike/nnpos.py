# training data for the "moved holes" network: every hole/notch group of a part is compared with the other parts of the same drawing,
# with past parts of the same size, and with its own mirror image. Errors are made by moving a group 10-50 mm (the kind of fix seen in 1221 -> 1223).
import sys,os,pickle,collections,numpy as np
sys.path.insert(0,'/tmp/full'); import id1
from scipy.spatial import cKDTree
IT,SC,KEY,PN,TYPE=id1.IT,id1.SC,id1.KEY,id1.PN,id1.TYPE
K=12; F=12; SH=[10,12.5,15,20,20,25,25,30,35,40,50]; CAP=90
def elems(g):
    "small elements: circles and short segments -> x,y,kind; corner flag; and end/bend coordinates"
    w,h=g['w'],g['h']; P=[(x,y,round(float(d),1)) for x,y,d in g['C']]
    for x1,y1,x2,y2 in g['L']:
        if max(abs(x1-x2),abs(y1-y2))<=150: P.append(((x1+x2)/2,(y1+y2)/2,-1. if abs(y1-y2)<abs(x1-x2) else -2.))
    P=np.array(P,float).reshape(-1,3); c=((P[:,0]<45)|(P[:,0]>w-45))&((P[:,1]<45)|(P[:,1]>h-45)) if len(P) else np.zeros(0,bool)
    return P,c
def clusters(P,c,gap=60):
    I=np.where(~c)[0]
    if not len(I): return []
    if len(I)>1500: return []
    par={i:i for i in range(len(I))}
    def f(i):
        while par[i]!=i: par[i]=par[par[i]]; i=par[i]
        return i
    for i,j in cKDTree(P[I,:2]).query_pairs(gap): par[f(i)]=f(j)
    d=collections.defaultdict(list)
    for i in range(len(I)): d[f(i)].append(I[i])
    return [np.array(v) for v in d.values()]
def co(v,L): 
    v=np.unique(np.round(np.r_[0,L,v],1)); return v if len(v)<=CAP else v[np.linspace(0,len(v)-1,CAP).astype(int)]
class Doc:
    def __init__(s,ks):
        s.ks=ks; s.E={}; BC=[];BV=[];s.V=[]
        for k in ks:
            g=IT[k][3]; P,c=elems(g); s.E[k]=(P,c)
            for ax,L in((0,g['w']),(1,g['h'])):
                u=co(P[:,ax],L)
                if len(u)<4: continue
                for m in(0,1): 
                    z=u if not m else np.round(L-u,1)[::-1]; BV.append(np.full(len(z),len(s.V))); BC.append(z); s.V.append((k,ax,m,L,z))
        s.BC=np.concatenate(BC) if BC else np.zeros(0); s.BV=np.concatenate(BV) if BV else np.zeros(0,int); s.LB=np.array([v[3] for v in s.V]); s.nB=np.array([len(v[4]) for v in s.V]); s.key=[(KEY[v[0]],SC[v[0]]) for v in s.V]
def frac(a,z,t=.65):
    if not len(a) or not len(z): return 0.
    i=np.clip(np.searchsorted(z,a),1,len(z)-1) if len(z)>1 else np.zeros(len(a),int); d=np.minimum(abs(z[i]-a),abs(z[i-1]-a)); return float((d<=t).mean())
def best(a,z,lim=60):
    "best common move of the group onto z: share matched, move"
    if len(z)==0: return 0.,0.
    d=(z[None]-a[:,None]).ravel(); d=d[abs(d)<=lim]; d=d[abs(d)>1.2]
    if not len(d): return 0.,0.
    q=np.round(d*2).astype(int); lo=q.min(); b=np.bincount(q-lo); b2=b.copy(); b2[1:]+=b[:-1]; i=np.arange(len(b2))+lo; sc=b2-abs(i)/2/400; j=sc.argmax(); return min(1.,b2[j]/len(a)),i[j]/2
def tokens(doc,k,P,c,cl,past):
    "features for every (group, axis) of a part whose elements are P"
    g=IT[k][3]; out=[]
    for ax,L in((0,g['w']),(1,g['h'])):
        A=co(P[:,ax],L); X=[np.unique(np.round(P[i,ax],1)) for i in cl]; al=[]
        if len(doc.BC):
            ok=np.array([doc.key[v]!=(KEY[k],SC[k]) for v in range(len(doc.V))]); sel=ok[doc.BV]; bc=doc.BC[sel]; bv=doc.BV[sel]
            for wi in range(3):
                off=(doc.LB-L)*(0,.5,1)[wi]; use=np.ones(len(doc.LB),bool) if wi==0 else abs(doc.LB-L)*(.5 if wi==1 else .5)>75
                d=(bc-off[bv])[None]-A[:,None]; m=(abs(d)<=150)&use[bv][None]; r,cc=np.nonzero(m)
                if not len(r): continue
                q=np.round((d[r,cc]+150)*2).astype(int); h=np.bincount(bv[cc]*601+q,minlength=len(doc.V)*601).reshape(-1,601); h2=h.copy(); h2[:,1:]+=h[:,:-1]; j=h2.argmax(1); v=h2[np.arange(len(h2)),j]
                for t in np.where(v>=4)[0]: al.append((v[t]**2/(doc.nB[t]+3),t,off[t]+j[t]/2-150-.25,v[t]))
        al.sort(key=lambda a:-a[0]); seen=set(); top=[]
        for a in al:
            if doc.V[a[1]][:2] in seen: continue
            seen.add(doc.V[a[1]][:2]); top.append(a)
            if len(top)>=K-4: break
        for x,i in zip(X,cl):
            rest=np.setdiff1d(A,x); T=[]
            for s,t,off,v in top:
                z=doc.V[t][4]-off; f0=frac(x,z); fd,de=best(x,z); fr=frac(rest,z); T.append([1,0,0,fr,np.log1p(fr*len(rest)),np.log1p(len(z)),f0,fd,de/50,abs(de)/50,abs(doc.LB[t]-L)/L if L else 0,1.*(doc.V[t][1]==ax)])
            z=np.round(L-A,1)[::-1]; zz=np.sort(L-x); f0=frac(x,z); fd,de=best(x,z); T.append([0,0,1,frac(rest,z),np.log1p(len(rest)),np.log1p(len(z)),f0,fd,de/50,abs(de)/50,((x[0]+x[-1]-L)/50 if abs(x[0]+x[-1]-L)<150 else 3),1.])
            for z,cnt,fr0 in past[ax]:
                f0=frac(x,z); fd,de=best(x,z); T.append([0,1,0,frac(rest,z),np.log1p(len(rest)),np.log1p(cnt),f0,fd,de/50,abs(de)/50,fr0,1.])
            T=np.array(T[:K],np.float32); M=np.zeros(K,np.float32); M[:len(T)]=1; TT=np.zeros((K,F),np.float32); TT[:len(T)]=T
            G=[ax,np.log1p(len(i)),np.log1p(len(x)),(x[-1]-x[0])/max(L,1),np.log(L+1)/8,min(x[0],L-x[-1])/max(L,1),len(cl)/10,np.log1p(len(top)),float((P[i,2]<0).mean()),len(past[ax])/3,1.*(TYPE[k]=='door'),1.*(TYPE[k]=='floor')]
            out.append((TT,M,np.array(G,np.float32)))
    return out   # len(cl)*2 : all groups for x, then all for y
BYSC=collections.defaultdict(list)
for k in range(len(IT)): BYSC[SC[k]].append(k)
def pastz(k,P0):
    n=IT[k][0]; pat=collections.defaultdict(set); r={}
    for j in BYSC[SC[k]]:
        if IT[j][0]!=n: pat[KEY[j]].add(IT[j][0]); r[KEY[j]]=j
    tot=sum(map(len,pat.values())); o={0:[],1:[]}
    for p,ds in sorted(pat.items(),key=lambda a:-len(a[1]))[:3]:
        g=IT[r[p]][3]; Q,_=elems(g)
        for ax,L in((0,g['w']),(1,g['h'])): o[ax].append((co(Q[:,ax],L),len(ds),len(ds)/tot))
    return o
def work(a):
    n,ks,seed,syn=a; rng=np.random.default_rng(seed); doc=Doc(ks); R=[]
    for k in ks:
        P,c=doc.E[k]; cl=clusters(P,c)
        if not cl or len(cl)>40: continue
        g=IT[k][3]; past=pastz(k,P); R.append((k,None,tokens(doc,k,P,c,cl,past),np.zeros(2*len(cl),np.int8)))
        if not syn or len(P)<2: continue
        for _ in range(syn):
            j=rng.integers(len(cl)); ax=int(rng.integers(2)) if g['h']>150 else 0; sz=lambda i:(len(i),tuple(sorted(P[i,2]))); mvg=[j]
            if rng.random()<.35: mvg=[i for i in range(len(cl)) if sz(cl[i])==sz(cl[j])]
            s=float(rng.choice(SH))*(1 if rng.random()<.5 else -1); L=(g['w'],g['h'])[ax]; I=np.concatenate([cl[i] for i in mvg])
            if P[I,ax].min()+s<3 or P[I,ax].max()+s>L-3: s=-s
            if P[I,ax].min()+s<3 or P[I,ax].max()+s>L-3: continue
            Q=P.copy(); Q[I,ax]+=s; y=np.zeros(2*len(cl),np.int8); y[[i+ax*len(cl) for i in mvg]]=1
            R.append((k,(s,ax,mvg),tokens(doc,k,Q,c,cl,past),y))
    return n,R
def bydoc():
    d=collections.defaultdict(list)
    for k in range(len(IT)):
        if not (PN[k] or '').startswith('RAL') and max(IT[k][3]['w'],IT[k][3]['h'])<=3500: d[IT[k][0]].append(k)
    return d
if __name__=='__main__':
    from multiprocessing import Pool
    B=bydoc(); J=[(n,B[n],i,1) for i,n in enumerate(sorted(B))]
    if len(sys.argv)>1: J=J[:int(sys.argv[1])]
    os.makedirs('/tmp/nn/pos',exist_ok=True)
    with Pool(4) as p:
        for q,(n,R) in enumerate(p.imap_unordered(work,J)):
            m=[(r[0],r[1],len(r[3])) for r in R]; T=np.array([t[0] for r in R for t in r[2]],np.float16); M=np.array([t[1] for r in R for t in r[2]],np.int8); G=np.array([t[2] for r in R for t in r[2]],np.float16); y=np.concatenate([r[3] for r in R]); pickle.dump((m,T,M,G,y),open('/tmp/nn/pos/%s.pkl'%n,'wb'))
            if q%40==0: print(q,n,T.shape,y.sum(),flush=True)
