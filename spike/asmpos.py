# hole/notch position against the assembly views of the same drawing.
# A group of holes is looked up in the views; around every place found, the rest of the part (other holes, ends, bends) must fit without moving along the part.
import sys,os,pickle,math,collections,numpy as np; sys.path.insert(0,'/tmp/full')
from scipy.spatial import cKDTree
import pnqty
LIM=60; SS=np.arange(-LIM,LIM+.5,.5); NS=len(SS)
def rnd(v): return round(float(v),1)
class View:
    "everything outside the parts list"
    def __init__(s,n,parts,prim=None):
        P=prim or pickle.load(open('/tmp/full/prim/%s.pkl'%n,'rb')); sk=pnqty.copies(parts); L=[p for i,p in enumerate(parts) if p.get('bb') and i not in sk]; s.list=L
        X=np.array([p['bb'][:2]+p['bb'][2:] if isinstance(p['bb'],(list,tuple)) else p['bb'] for p in L],float); xs=np.sort(X[:,0]); s.x0=x0=np.percentile(xs,2)-400; x1=X[:,2].max()+400
        out=lambda x:(x<x0)|(x>x1)
        s.prim=P; c=[];e=[];sg=[]
        for q in P:
            if q[0]=='C':
                if out(q[1]): c.append((q[1],q[2],round(2*q[3],1)))
            elif q[0]=='L' and out(q[1]) and out(q[3]): e+=[(q[1],q[2]),(q[3],q[4])]; sg.append(q[1:5])
        u=lambda a:np.unique(np.round(np.array(a,float).reshape(-1,len(a[0]) if a else 2),1),axis=0); s.C=u(c) if c else np.zeros((0,3)); s.E=u(e) if e else np.zeros((0,2)); s.S=np.array(sg,float).reshape(-1,4)
        s.A=np.unique(np.r_[s.C[:,:2],s.E],axis=0); s.T=cKDTree(s.A) if len(s.A) else None; s.Tx=cKDTree(s.A/[100,1]) if len(s.A) else None; s.Ty=cKDTree(s.A/[1,100]) if len(s.A) else None
        s.per=[(abs(s.S[:,a]-s.S[:,a+2])<.05) for a in(0,1)]
def orient(g,o):
    g=np.array(g,float)
    if o&1: g[:,0]*=-1
    if o&2: g[:,1]*=-1
    return g[:,::-1] if o&4 else g
def geom(v,b):
    "points of a part (x,y,d; d=-1 for line ends), relative to its corner, and the x of its outline steps and bend marks"
    w,h=b[2]-b[0],b[3]-b[1]; p=set(); rf={0.,rnd(w)}
    return w,h,p,rf
def allparts(v):
    "points per listed part, found through a grid so that each drawing is read once"
    bb=[p['bb'] for p in v.list]; T=[set() for _ in bb]; RF=[{0.,rnd(b[2]-b[0])} for b in bb]; g=collections.defaultdict(list)
    for i,b in enumerate(bb):
        for x in range(int(b[0]//500),int(b[2]//500)+1):
            for y in range(int(b[1]//500),int(b[3]//500)+1): g[x,y].append(i)
    for q in v.prim:
        if q[0]=='A': continue
        for i in g.get((int(q[1]//500),int(q[2]//500)),()):
            b=bb[i]; w=b[2]-b[0]; ins=lambda x,y:b[0]-1<=x<=b[2]+1 and b[1]-1<=y<=b[3]+1
            if q[0]=='C':
                if ins(q[1],q[2]):
                    x,y=rnd(q[1]-b[0]),rnd(q[2]-b[1]); T[i].add((x,y,round(2*q[3],1)))
                    if q[3]<=1.05 and (x<80 or w-x<80): RF[i].add(x)
            elif ins(q[1],q[2]) and ins(q[3],q[4]):
                a=(rnd(q[1]-b[0]),rnd(q[2]-b[1])); c=(rnd(q[3]-b[0]),rnd(q[4]-b[1]))
                if max(abs(a[0]-c[0]),abs(a[1]-c[1]))<=150: T[i]|={a+(-1.,),c+(-1.,)}
                if abs(a[0]-c[0])<.15 and (a[0]<80 or w-a[0]<80): RF[i].add(a[0])
    return [(b[2]-b[0],b[3]-b[1],np.array(sorted(t),float).reshape(-1,3),np.array(sorted(r))) for b,t,r in zip(bb,T,RF)]
def split(P,w,h,gap=70):
    c=((P[:,0]<45)|(P[:,0]>w-45))&((P[:,1]<45)|(P[:,1]>h-45)); I=np.where(~c&(P[:,2]!=.5))[0]
    if not 1<len(I)<=1200: return []
    par=list(range(len(I)))
    def f(i):
        while par[i]!=i: par[i]=par[par[i]]; i=par[i]
        return i
    for i,j in cKDTree(P[I,:2]).query_pairs(gap): par[f(i)]=f(j)
    d=collections.defaultdict(list)
    for i in range(len(I)): d[f(i)].append(I[i])
    return [np.array(q) for q in d.values() if len(q)>=4]
def places(v,G,mx=150):
    "where a group (n,3) is drawn in the views: [(orientation, translation)]"
    r=[]; d=G[:,2]; circ=np.where(d>2.2)[0]; seed=circ[0] if len(circ) else 0
    if len(circ):
        k=collections.Counter(d[circ]).most_common(1)[0][0]; seed=circ[d[circ]==k][0]; src=v.C[abs(v.C[:,2]-k)<.15][:,:2]
    else: src=v.E
    if not len(src): return []
    far=np.argsort(-abs(G[:,:2]-G[seed,:2]).sum(1)); order=list(dict.fromkeys([far[0],far[len(far)//2]]+list(far[np.linspace(0,len(far)-1,min(14,len(far))).astype(int)])))
    for o in range(8):
        g=orient(G[:,:2],o); t=src-g[seed]
        ms=np.zeros(len(t),int); al=1 if len(G)>=20 else 0      # one missing point is allowed in a big group
        for q in order:
            ms+=v.T.query(t+g[q],p=np.inf,distance_upper_bound=.8)[0]>=.8; k_=ms<=al; t,ms=t[k_],ms[k_]
            if not len(t): break
        for x in t[:400]:
            if (v.T.query(g+x,p=np.inf,distance_upper_bound=.8)[0]<.8).mean()>=.95 and not any(o==a and abs(x-b).max()<2 for a,b in r): r.append((o,x))
        if len(r)>mx: return []
    return r
def fit(v,P,I,rf,h,o,t):
    "evidence for every move s of the rest of the part, along the part: other holes (2D) and ends/bends (lines)"
    ax=1 if o&4 else 0; sg=-1 if o&1 else 1; st=np.setdiff1d(np.arange(len(P)),I); c=((P[st,0]<45)|(P[st,0]>P[:,0].max()-45)); out2=np.zeros(NS); n2=0
    q=st[~c]; full=0.
    if len(q):
        g=orient(P[q,:2],o)+t; sc=np.array([100,1.]) if ax==0 else np.array([1.,100]); tr=v.Tx if ax==0 else v.Ty
        for a,b in zip(g,tr.query_ball_point(g/sc,.6,p=np.inf)):
            if b: s=np.unique(np.clip(np.round((v.A[b][:,ax]-a[ax])*2).astype(int)+2*LIM,0,NS-1)); s=np.unique(np.r_[s,np.clip(s+1,0,NS-1)]); out2[s]+=1
        n2=len(q)
    cn=st[c]; f3=np.zeros(NS)          # flat corners drawn too = an unfolded copy of the part, not a view
    if len(cn): g=orient(P[cn,:2],o)+t; full=max(float((v.T.query(g+(np.array([s,0]) if ax==0 else np.array([0,s])),p=np.inf,distance_upper_bound=.8)[0]<.8).mean()) for s in (0,)) 
    cr=(orient(P[I,:2],o)+t)[:,1-ax]; S=v.S; lo,hi=cr.min()-h,cr.max()+h; m=v.per[ax]; a=np.minimum(S[m][:,1-ax],S[m][:,3-ax]); b=np.maximum(S[m][:,1-ax],S[m][:,3-ax]); z=S[m][(b>=lo)&(a<=hi)&(b-a>15)][:,ax]; e=t[ax]+sg*rf; z=z[(z>e.min()-LIM-2)&(z<e.max()+LIM+2)]; z=np.unique(np.round(z,1)); out1=np.zeros(NS)
    if len(z):
        for x in e:
            k=np.round((z-x)*2).astype(int)+2*LIM; k=k[(k>=1)&(k<NS-1)]; k=np.unique(np.r_[k-1,k,k+1]); out1[k]+=1
    if sg<0: out1,out2=out1[::-1],out2[::-1]
    return out2,n2,out1,len(rf),full
def summary(o2,n2,o1,n1,full):
    Z=abs(SS)<=4; F=~(abs(SS)<=7); e1=o1-o1.mean(); r=[]
    a2=o2[Z].max() if n2 else 0; b2=o2[F].max() if n2 else 0; s2=SS[F][o2[F].argmax()] if n2 else 0
    c=o2+o1; cz=c[Z].max(); cf=c[F].max(); sf=SS[F][c[F].argmax()]
    return dict(n2=n2,near2=a2,far2=b2,s2=s2,near1=e1[Z].max(),far1=e1[F].max(),s1=SS[F][e1[F].argmax()],sd1=o1.std(),nr=n1,near=cz-c.mean(),far=cf-c.mean(),s=sf,full=full)
def run(n,parts,prim=None,only=None,shift=None):
    "[(part, group, size, [summary per place])]; shift=rng makes a copy with one group moved in the list"
    v=View(n,parts,prim); R=[]
    if v.T is None or len(v.A)<200: return R
    for i,(w,h,P,rf) in enumerate(allparts(v)):
        if len(P)<4 or w>3500 or (only and not only(v.list[i])): continue
        for gi,I in enumerate(split(P,w,h)):
            G=P[I]; pl=places(v,G)
            if not pl: continue
            q=[fit(v,P,I,rf,h,o,t)+((o,rnd(t[0]),rnd(t[1])),) for o,t in pl]; R.append((v.list[i],gi,(len(I),rnd(P[I,0].min()),rnd(P[I,0].max())),len(pl),q))
    return R
def job(a):
    n,parts,o=a
    try: R=run(n,parts)
    except Exception as e: R=repr(e)
    pickle.dump([({k:p[k] for k in('txt','pn','t','L','W','bb')},g,z,k,[(x[0].astype(np.uint16),x[1],x[2].astype(np.uint16),x[3],x[4],x[5]) for x in q]) for p,g,z,k,q in R] if isinstance(R,list) else R,open(o,'wb')); return n,len(R)
if __name__=='__main__':
    from multiprocessing import Pool
    os.makedirs('/tmp/nn/asm',exist_ok=True); D=pickle.load(open('/tmp/full/res/docs3.pkl','rb')); O=pickle.load(open('/tmp/one_2cee1c48f819/res/docs3.pkl','rb')); te=pickle.load(open('/tmp/full/res/pos_model.pkl','rb'))['test']
    J=[('2cee1c48f819',O['2cee1c48f819']['parts']),('4b492895f449',D['4b492895f449']['parts'])]+[(n,D[n]['parts']) for n in te]+[(n,D[n]['parts']) for n in sorted(D) if n not in te and n!='4b492895f449']
    J=[(n,p,'/tmp/nn/asm/%s.pkl'%n) for n,p in J if not os.path.exists('/tmp/nn/asm/%s.pkl'%n)]
    with Pool(4) as p:
        for n,k in p.imap_unordered(job,J): print(n,k,flush=True)
