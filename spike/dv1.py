import pickle,collections,numpy as np,sys
from scipy import ndimage
from scipy.spatial import cKDTree
D=pickle.load(open('res/docs3.pkl','rb'))
ROWS=collections.defaultdict(list)
for r in pickle.load(open('res/dcls_all.pkl','rb')): ROWS[r[0]].append(r)
MARK=(0.5,1.5,2.0)
def load(n):
    G,T,Dm=pickle.load(open('out/%s.pkl'%n,'rb')); P=pickle.load(open('prim/%s.pkl'%n,'rb'))
    L=np.array([p[1:5] for p in P if p[0]=='L'],float).reshape(-1,4); C=np.array([p[1:4] for p in P if p[0]=='C'],float).reshape(-1,3)
    return T,L,C
def views(n,T,L,C):
    """FRONT VIEW / REAR VIEW regions: connected drawing blob right above each label"""
    bbs=[p['bb'] for p in D[n]['parts'] if p.get('bb')]
    out=[]
    labs=[(t[0],t[1],t[2].strip().upper().replace(' ','')) for t in T]
    labs=[l for l in labs if l[2] in('FRONTVIEW','REARVIEW')]
    import src
    G=pickle.load(open('out/%s.pkl'%n,'rb'))[0]; FR=src.frames(G)
    for lx,ly,k in labs:
        x0,x1,y0,y1=lx-12000,lx+12000,ly+60,ly+5000
        fr=[f for f in FR if f[0]<=lx<=f[2] and f[1]<=ly<=f[3]]
        if fr: x0=max(x0,fr[0][0]); x1=min(x1,fr[0][2]); y1=min(y1,fr[0][3])
        mx=(L[:,0]+L[:,2])/2; my=(L[:,1]+L[:,3])/2
        m=(mx>x0)&(mx<x1)&(my>y0)&(my<y1)
        if m.sum()<20: continue
        S=50; W=int((x1-x0)/S)+1; H=int((y1-y0)/S)+1; g=np.zeros((H,W),bool)
        for a in np.linspace(0,1,81):   # sample along lines
            px=L[m,0]+a*(L[m,2]-L[m,0]); py=L[m,1]+a*(L[m,3]-L[m,1])
            ok=(px>x0)&(px<x1)&(py>y0)&(py<y1); g[((py[ok]-y0)/S).astype(int),((px[ok]-x0)/S).astype(int)]=True
        g2=ndimage.binary_dilation(g,iterations=2); lab,nl=ndimage.label(g2)
        best=None
        for i,sl in enumerate(ndimage.find_objects(lab),1):
            bx0=x0+sl[1].start*S; bx1=x0+sl[1].stop*S; by0=y0+sl[0].start*S; by1=y0+sl[0].stop*S
            if by0-ly>900 or by1-by0<1200 or bx1-bx0<500: continue
            if not (bx0-300<=lx<=bx1+300): continue
            a=(bx1-bx0)*(by1-by0)
            if best is None or a>best[0]: best=(a,(bx0,by0,bx1,by1))
        if best:
            b=best[1]
            # skip if it is mostly a part area
            out.append((k[0],b))
    return out
def feats_view(b,L,C,bbs):
    def inbb(x,y):
        m=np.zeros(len(x),bool)
        for q in bbs: m|=(x>=q[0]-5)&(x<=q[2]+5)&(y>=q[1]-5)&(y<=q[3]+5)
        return m
    mc=(C[:,0]>=b[0])&(C[:,0]<=b[2])&(C[:,1]>=b[1])&(C[:,1]<=b[3]); Cv=C[mc]; Cv=Cv[~inbb(Cv[:,0],Cv[:,1])]
    E=np.vstack([L[:,:2],L[:,2:]]); ln=np.hypot(L[:,2]-L[:,0],L[:,3]-L[:,1]); ln=np.concatenate([ln,ln])
    me=(E[:,0]>=b[0])&(E[:,0]<=b[2])&(E[:,1]>=b[1])&(E[:,1]<=b[3])&(ln>=15); Ev=E[me]; Ev=Ev[~inbb(Ev[:,0],Ev[:,1])]
    Ev=np.unique(np.round(Ev,1),axis=0)
    return Cv,Ev
def feats_part(bb,L,C):
    x0,y0,x1,y1=bb
    mc=(C[:,0]>=x0-1)&(C[:,0]<=x1+1)&(C[:,1]>=y0-1)&(C[:,1]<=y1+1); Cp=C[mc].copy()
    d=np.round(2*Cp[:,2],1); Cp=Cp[~np.isin(d,MARK)]
    m=(L[:,0]>=x0-1)&(L[:,0]<=x1+1)&(L[:,1]>=y0-1)&(L[:,1]<=y1+1)&(L[:,2]>=x0-1)&(L[:,2]<=x1+1)&(L[:,3]>=y0-1)&(L[:,3]<=y1+1)
    Lp=L[m]; ln=np.hypot(Lp[:,2]-Lp[:,0],Lp[:,3]-Lp[:,1]); Lp=Lp[ln>=15]
    I=40
    inn=(np.minimum(Lp[:,0],Lp[:,2])>x0+I)&(np.maximum(Lp[:,0],Lp[:,2])<x1-I)&(np.minimum(Lp[:,1],Lp[:,3])>y0+I)&(np.maximum(Lp[:,1],Lp[:,3])<y1-I)
    Lp=Lp[inn]; Ep=np.unique(np.round(np.vstack([Lp[:,:2],Lp[:,2:]]),1),axis=0) if len(Lp) else np.zeros((0,2))
    ci=(Cp[:,0]>x0+I)&(Cp[:,0]<x1-I)&(Cp[:,1]>y0+I)&(Cp[:,1]<y1-I)
    cx,cy=(x0+x1)/2,(y0+y1)/2
    Cp[:,0]-=cx; Cp[:,1]-=cy; Ep=Ep-[cx,cy]
    return Cp,ci,Ep
ROT=[(a,f) for f in (1,-1) for a in range(4)]
TRY=4
def tr(P,a,f):
    x=P[:,0]*f; y=P[:,1]
    for _ in range(a): x,y=-y,x
    return np.c_[x,y]
def place(Cp,ci,Ep,Cv,Ev,vb,hw,hh,tol=1.5,allc=None):
    """best rigid placement of part features on view features. returns (score, a,f,dx,dy, matched masks)"""
    best=(0,)
    dv=np.round(2*Cv[:,2],1) if len(Cv) else np.zeros(0)
    tC=cKDTree(Cv[:,:2]) if len(Cv) else None; tE=cKDTree(Ev) if len(Ev) else None
    dp=np.round(2*Cp[:,2],1)
    nI=int(ci.sum())+len(Ep)
    if nI<3: return None
    for a,f in ROT:
        Pc=tr(Cp,a,f); Pe=tr(Ep,a,f); Q=[]
        for i in np.where(ci)[0]:
            j=np.where(np.abs(dv-dp[i])<=0.11)[0]
            if len(j): Q.append(np.round((Cv[j,:2]-Pc[i])/2).astype(np.int64))
        if len(Pe) and len(Ev):
            sel=Pe if len(Pe)<=60 else Pe[np.random.RandomState(0).choice(len(Pe),60,replace=False)]
            Q.append(np.round((Ev[None,:,:]-sel[:,None,:])/2).astype(np.int64).reshape(-1,2))
        if not Q: continue
        Q=np.vstack(Q); key=Q[:,0]*4000000+Q[:,1]; u,cn=np.unique(key,return_counts=True); o=np.argsort(-cn)[:40]
        class V:
            def most_common(self,k): return [((int(np.round(u[i]/4000000)),int(u[i]-4000000*np.round(u[i]/4000000))),int(cn[i])) for i in o]
        votes=V()
        W2,H2=(hw,hh) if a%2==0 else (hh,hw); tried=0
        for (vx,vy),c in votes.most_common(40):
            if c<3 or tried>=TRY: break
            dx,dy=2*vx,2*vy
            if dx-W2<vb[0]-150 or dx+W2>vb[2]+150 or dy-H2<vb[1]-150 or dy+H2>vb[3]+150: continue
            tried+=1
            # refine
            for it in range(2):
                off=[]
                if tC is not None and len(Pc):
                    d,j=tC.query(Pc+[dx,dy]); ok=(d<=3)&(np.abs(dv[j]-dp)<=0.11); off+=list(Cv[j[ok],:2]-Pc[ok])
                if tE is not None and len(Pe):
                    d,j=tE.query(Pe+[dx,dy]); ok=d<=3; off+=list(Ev[j[ok]]-Pe[ok])
                if off: dx,dy=np.median(np.array(off),0)
            mc=np.zeros(len(Pc),bool); me=np.zeros(len(Pe),bool)
            if tC is not None and len(Pc):
                d,j=tC.query(Pc+[dx,dy]); mc=(d<=tol)&(np.abs(dv[j]-dp)<=0.11)
            if tE is not None and len(Pe):
                d,j=tE.query(Pe+[dx,dy]); me=d<=tol
            s=int((mc&ci).sum())+int(me.sum())
            if allc is not None: allc.append((s,a,f,float(dx),float(dy),mc,me))
            if s>best[0]: best=(s,a,f,float(dx),float(dy),mc,me)
    if best[0]==0: return (0,0,1,0,0,np.zeros(len(Cp),bool),np.zeros(len(Ep),bool))
    return best
def cands(n):
    R=ROWS.get(n,[]); dk=set(); 
    for r in R:
        if r[7]>=0.5: dk.add((r[3],r[4],r[5])); dk.add(r[2][:6] if r[2] else None)
    dk.discard(None)
    return [r for r in R if r[7]>=0.5 or (r[3],r[4],r[5]) in dk or (r[2] and r[2][:6] in dk)]
def work(n,other=None):
    try:
        T,L,C=load(n); bbs=[p['bb'] for p in D[n]['parts'] if p.get('bb')]
        if other:
            T2,L2,C2=load(other); bb2=[p['bb'] for p in D[other]['parts'] if p.get('bb')]; V=views(other,T2,L2,C2); VF=[(k,b)+feats_view(b,L2,C2,bb2) for k,b in V]
        else:
            V=views(n,T,L,C); VF=[(k,b)+feats_view(b,L,C,bbs) for k,b in V]
        res=[]
        for r in cands(n):
            p=D[n]['parts'][r[1]]; Cp,ci,Ep=feats_part(p['bb'],L,C); nI=int(ci.sum())+len(Ep)
            best=None
            for vi,(k,b,Cv,Ev) in enumerate(VF):
                o=place(Cp,ci,Ep,Cv,Ev,b,(p['bb'][2]-p['bb'][0])/2,(p['bb'][3]-p['bb'][1])/2)
                if o is None: continue
                if best is None or o[0]>best[1][0]: best=(vi,o)
            res.append(dict(doc=n,pi=r[1],pn=r[2],t=r[3],w=r[4],h=r[5],prob=r[7],nC=int(ci.sum()),nE=len(Ep),nI=nI,view=None if best is None else VF[best[0]][0],vi=None if best is None else best[0],
                 s=0 if best is None else best[1][0],pl=None if best is None else best[1][1:5],mc=None if best is None else int((best[1][5]&ci).sum()),me=None if best is None else int(best[1][6].sum())))
        return n,[(k,b,len(Cv),len(Ev)) for k,b,Cv,Ev in VF],res
    except Exception as e:
        import traceback; return n,'ERR '+traceback.format_exc()[-300:],[]
if __name__=='__main__':
    from multiprocessing import Pool
    ns=sorted(D)
    if len(sys.argv)>1 and sys.argv[1]=='one':
        o=work(sys.argv[2]); print(o[1]); [print({k:v for k,v in r.items() if k!='doc'}) for r in o[2]]; sys.exit()
    with Pool(4) as p: R=p.map(work,ns,chunksize=2)
    pickle.dump(R,open('res/dv1.pkl','wb'))
    err=[r for r in R if isinstance(r[1],str)]; print('err',len(err),err[:2])
    nv=collections.Counter(len(r[1]) for r in R if not isinstance(r[1],str)); print('views per doc',sorted(nv.items()))
    A=[x for r in R for x in r[2]]; B=[x for x in A if x['nI']>=3]
    print('candidates',len(A),'with>=3 inner feats',len(B))
    fr=np.array([x['s']/x['nI'] for x in B]); print('share placed with >=50% inner feats',round(100*(fr>=0.5).mean(),1),'>=70%',round(100*(fr>=0.7).mean(),1),'>=90%',round(100*(fr>=0.9).mean(),1),'all',round(100*(fr>=0.999).mean(),1))
