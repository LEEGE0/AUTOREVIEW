# door flat pattern vs FRONT/REAR VIEW (도어타공도): raster placement + per-object coverage
import pickle,collections,numpy as np,sys
from scipy import ndimage,signal
import dv1
D=dv1.D; S=10.0; I=40
def pts(L,C,A,box,maxlen=None):
    """sample points (x,y) of primitives inside box"""
    x0,y0,x1,y1=box; out=[]
    if len(L):
        m=(np.minimum(L[:,0],L[:,2])>=x0)&(np.maximum(L[:,0],L[:,2])<=x1)&(np.minimum(L[:,1],L[:,3])>=y0)&(np.maximum(L[:,1],L[:,3])<=y1)
        Lm=L[m]; ln=np.hypot(Lm[:,2]-Lm[:,0],Lm[:,3]-Lm[:,1])
        if maxlen: Lm=Lm[ln<=maxlen]; ln=ln[ln<=maxlen]
        for k in range(0,41):
            a=k/40; sel=(ln>=k*5) | (k==40) | (k==0)
            out.append(np.c_[Lm[sel,0]+a*(Lm[sel,2]-Lm[sel,0]),Lm[sel,1]+a*(Lm[sel,3]-Lm[sel,1])])
    if len(C):
        m=(C[:,0]>=x0)&(C[:,0]<=x1)&(C[:,1]>=y0)&(C[:,1]<=y1); Cm=C[m]
        for t in np.linspace(0,2*np.pi,12,endpoint=False): out.append(np.c_[Cm[:,0]+Cm[:,2]*np.cos(t),Cm[:,1]+Cm[:,2]*np.sin(t)])
    if len(A):
        m=(A[:,0]>=x0)&(A[:,0]<=x1)&(A[:,1]>=y0)&(A[:,1]<=y1)&(A[:,2]<300); Am=A[m]
        a0=Am[:,3]; a1=Am[:,4]; a1=np.where(a1<a0,a1+2*np.pi,a1)
        for k in range(7):
            t=a0+(a1-a0)*k/6; out.append(np.c_[Am[:,0]+Am[:,2]*np.cos(t),Am[:,1]+Am[:,2]*np.sin(t)])
    return np.vstack(out) if out else np.zeros((0,2))
def load(n):
    P=pickle.load(open('prim/%s.pkl'%n,'rb')); T=pickle.load(open('out/%s.pkl'%n,'rb'))[1]
    L=np.array([p[1:5] for p in P if p[0]=='L'],float).reshape(-1,4); C=np.array([p[1:4] for p in P if p[0]=='C'],float).reshape(-1,3); A=np.array([p[1:6] for p in P if p[0]=='A'],float).reshape(-1,5)
    return T,L,C,A
def raster(P,box):
    x0,y0,x1,y1=box; W=int(np.ceil((x1-x0)/S))+1; H=int(np.ceil((y1-y0)/S))+1; g=np.zeros((H,W),bool)
    if len(P):
        ix=((P[:,0]-x0)/S).astype(int); iy=((P[:,1]-y0)/S).astype(int); ok=(ix>=0)&(ix<W)&(iy>=0)&(iy<H); g[iy[ok],ix[ok]]=True
    return g
def viewmask(b,L,C,A,bbs):
    P=pts(L,C,A,b,maxlen=400)
    if len(P):
        m=np.zeros(len(P),bool)
        for q in bbs: m|=(P[:,0]>=q[0]-5)&(P[:,0]<=q[2]+5)&(P[:,1]>=q[1]-5)&(P[:,1]<=q[3]+5)
        P=P[~m]
    return raster(P,b)
def partmask(bb,L,C,A):
    x0,y0,x1,y1=bb; inner=(x0+I,y0+I,x1-I,y1-I)
    Cm=C[~np.isin(np.round(2*C[:,2],1),dv1.MARK)] if len(C) else C
    P=pts(L,Cm,A,inner)
    return raster(P,(x0,y0,x1,y1))
def orient(g,a,f):
    if f==-1: g=g[:,::-1]
    return np.rot90(g,a)
def place(pm,vd,exact=None):
    """pm: part inner mask; vd: dilated view mask. returns best (cover,a,f,iy,ix)"""
    best=(-1,)
    n=pm.sum()
    for f in (1,-1):
        for a in range(4):
            g=orient(pm,a,f)
            if g.shape[0]>vd.shape[0]+30 or g.shape[1]>vd.shape[1]+30: continue
            pad=15; V=np.pad(vd,pad).astype(np.float32)
            if g.shape[0]>V.shape[0] or g.shape[1]>V.shape[1]: continue
            c=signal.fftconvolve(V,g[::-1,::-1].astype(np.float32),mode='valid')
            iy,ix=np.unravel_index(np.argmax(c),c.shape); v=float(c[iy,ix])
            if v>best[0]: best=(v,a,f,iy-pad,ix-pad)
    return best
def objects(g):
    lab,nl=ndimage.label(ndimage.binary_dilation(g,iterations=2)); return lab*g,nl
def work(n,other=None):
    try:
        T,L,C,A=load(n); bbs=[p['bb'] for p in D[n]['parts'] if p.get('bb')]
        if other:
            T2,L2,C2,A2=load(other); bb2=[p['bb'] for p in D[other]['parts'] if p.get('bb')]; V=dv1.views(other,T2,L2,C2); VM=[(k,b,viewmask(b,L2,C2,A2,bb2)) for k,b in V]
        else:
            V=dv1.views(n,T,L,C); VM=[(k,b,viewmask(b,L,C,A,bbs)) for k,b in V]
        VD=[ndimage.binary_dilation(m,iterations=2) for k,b,m in VM]
        res=[]
        for r in dv1.cands(n):
            p=D[n]['parts'][r[1]]; pm=partmask(p['bb'],L,C,A); npx=int(pm.sum())
            rec=dict(doc=n,pi=r[1],pn=r[2],t=r[3],w=r[4],h=r[5],prob=r[7],npx=npx,view=None)
            if npx>=3 and VM:
                best=None
                for vi,vd in enumerate(VD):
                    o=place(pm,vd)
                    if o[0]>=0 and (best is None or o[0]>best[1][0]): best=(vi,o)
                if best:
                    vi,(v,a,f,iy,ix)=best; g=orient(pm,a,f); lab,nl=objects(g); vd=np.pad(VD[vi],40)
                    sub=vd[iy+40:iy+40+g.shape[0],ix+40:ix+40+g.shape[1]]
                    ob=[]
                    for i in range(1,nl+1):
                        m=lab==i; ys,xs=np.where(m); ob.append((int(m.sum()),float(sub[m].mean()),int(xs.min()),int(ys.min()),int(xs.max()),int(ys.max())))
                    rec.update(view=VM[vi][0],vi=vi,cov=v/npx,pl=(a,f,int(iy),int(ix)),ob=ob,vb=VM[vi][1])
            res.append(rec)
        return n,[(k,b) for k,b,m in VM],res
    except Exception as e:
        import traceback; return n,'ERR '+traceback.format_exc()[-400:],[]
def summ(R,tag):
    A=[x for r in R for x in r[2] if x.get('view')]
    ob=[(o[0],o[1]) for x in A for o in x['ob']]
    cv=np.array([c for _,c in ob]); print(tag,'doors placed',len(A),'objects',len(ob),'object covered>=50%%: %.1f'%(100*(cv>=.5).mean()),'>=80%%: %.1f'%(100*(cv>=.8).mean()))
    allok=np.array([all(o[1]>=.5 for o in x['ob']) for x in A]); n1=np.array([sum(o[1]<.5 for o in x['ob'])==1 for x in A]); print('  doors with every object covered: %.1f'%(100*allok.mean()),' exactly one uncovered: %.1f'%(100*n1.mean()),' median objects/door',np.median([len(x['ob']) for x in A]))
    for t in ('PKO','옥외','PKI','옥내'):
        B=[x for x in A if D[x['doc']]['meta']['typ']==t]
        if B: print('  ',t,len(B),'all objects covered %.1f'%(100*np.mean([all(o[1]>=.5 for o in x['ob']) for x in B])),'objects covered %.1f'%(100*np.mean([o[1]>=.5 for x in B for o in x['ob']])))
if __name__=='__main__':
    from multiprocessing import Pool
    ns=sorted(D)
    if sys.argv[1]=='one':
        o=work(sys.argv[2]); print(o[1]); [print({k:v for k,v in r.items() if k not in('doc','vb','prob')}) for r in o[2]]; sys.exit()
    if sys.argv[1]=='real':
        with Pool(4) as p: R=p.map(work,ns,chunksize=2)
        pickle.dump(R,open('res/dv2.pkl','wb')); print('err',[r for r in R if isinstance(r[1],str)][:2]); summ(R,'REAL')
    if sys.argv[1]=='ctrl':
        # control: views of another drawing of the same type
        rs=np.random.RandomState(0); byt=collections.defaultdict(list)
        R0=pickle.load(open('res/dv2.pkl','rb')); has=[r[0] for r in R0 if not isinstance(r[1],str) and len(r[1])>0]
        for n in has: byt[D[n]['meta']['typ']].append(n)
        jobs=[]
        for n in has:
            c=[m for m in byt[D[n]['meta']['typ']] if m!=n]
            if c: jobs.append((n,c[rs.randint(len(c))]))
        with Pool(4) as p: R=p.starmap(work,jobs,chunksize=2)
        pickle.dump(R,open('res/dv2c.pkl','wb')); summ(R,'CONTROL')
