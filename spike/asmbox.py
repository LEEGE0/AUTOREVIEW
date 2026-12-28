# hole groups against the plate drawn around them in the assembly views.
# A group is looked up in the views (holes, or the mounting holes of the devices drawn there); then only lines that span the plate from edge to edge
# (both ends on a height step of the part) count as the plate's ends. Both ends must agree on the same move.
import sys,os,pickle,collections,numpy as np; sys.path.insert(0,'/tmp/full')
from scipy.spatial import cKDTree
import asmpos as A
LIM=70; TOL=1.5
def levels(P,s,k):
    "steps of the outline along axis k: the ends plus corner notch corners and bend marks within 80 of an end"
    c=P[:,k]; o=P[:,1-k]; so=s[1-k]; m=((o<60)|(o>so-60))&((c<80)|(c>s[k]-80))&((P[:,2]<0)|(P[:,2]<=2.1)); r=np.unique(np.round(np.r_[0,s[k],c[m]],1)); keep=[r[0]]
    for x in r[1:]:
        if x-keep[-1]>.6: keep.append(x)
    return np.array(keep)
def loose(v,G,cT,mx=60):
    "place by circle centres only, any diameter: device mounting holes are drawn with other symbols than the punched hole"
    r=[]; g0=G[G[:,2]>2.2][:,:2]
    if len(g0)<4: return r
    far=np.argsort(-abs(g0-g0[0]).sum(1)); order=list(dict.fromkeys([far[0],far[len(far)//2]]+list(range(1,min(len(g0),14)))))
    for o in range(8):
        g=A.orient(g0,o); t=v.CC-g[0]
        for q in order:
            t=t[cT.query(t+g[q],p=np.inf,distance_upper_bound=.8)[0]<.8]
            if not len(t): break
        for x in t[:200]:
            if (cT.query(g+x,p=np.inf,distance_upper_bound=.8)[0]<.8).mean()>=.95 and not any(o==a and abs(x-b).max()<2 for a,b in r): r.append((o,x))
        if len(r)>mx: return []
    return r
def bitmap(X,M=8192):
    b=np.zeros((M,M),bool); c=np.floor(X).astype(np.int64)
    for i in(-1,0,1):
        for j in(-1,0,1): b[(c[:,0]+i)%M,(c[:,1]+j)%M]=True
    return b
def places(v,G,mx=150):
    "asmpos.places with a bitmap as the first filter; the last check is the same exact one"
    r=[]; d=G[:,2]; circ=np.where(d>2.2)[0]; seed=0
    if len(circ): k=collections.Counter(d[circ]).most_common(1)[0][0]; seed=circ[d[circ]==k][0]; src=v.C[abs(v.C[:,2]-k)<.15][:,:2]
    else: src=v.E
    if not len(src): return []
    far=np.argsort(-abs(G[:,:2]-G[seed,:2]).sum(1)); order=list(dict.fromkeys([far[0],far[len(far)//2]]+list(far[np.linspace(0,len(far)-1,min(14,len(far))).astype(int)]))); al=1 if len(G)>=20 else 0
    for o in range(8):
        g=A.orient(G[:,:2],o); t=src-g[seed]; ms=np.zeros(len(t),np.int8)
        for q in order:
            c=np.floor(t+g[q]).astype(np.int64)&8191; ms+=~v.bm[c[:,0],c[:,1]]; k_=ms<=al; t,ms=t[k_],ms[k_]
            if not len(t): break
        for q in order if len(t) else ():            # exact check of the survivors, all at once
            t=t[v.T.query(t+g[q],p=np.inf,distance_upper_bound=.8)[0]<.8] if not al else t
            if not len(t): break
        for x in t[:400]:
            if (v.T.query(g+x,p=np.inf,distance_upper_bound=.8)[0]<.8).mean()>=.95 and not any(o==a and abs(x-b).max()<2 for a,b in r):
                r.append((o,x))
                if len(r)>mx: return []
    return r
def ends(v,s,lx,ly,o,t):
    "[per part axis: (distances line-level at the low end, at the high end, unfolded copy at the move)]"
    out=[]
    for k in(0,1):                                  # part axis along which the plate ends are looked for
        ax=(1-k) if o&4 else k; sg=-1 if o&(1<<k) else 1; sc=-1 if o&(1<<(1-k)) else 1; lv=(lx,ly)[k]; lc=(ly,lx)[k]; H=s[1-k]
        S=v.S[v.per[ax]]; p=(S[:,ax]-t[ax])*sg; a=(S[:,1-ax]-t[1-ax])*sc; b=(S[:,3-ax]-t[1-ax])*sc; a,b=np.minimum(a,b),np.maximum(a,b)
        q=(b-a>=.5*H)&(p>-LIM-90)&(p<s[k]+LIM+90)&(a>-6)&(b<H+6); p,a,b=p[q],a[q],b[q]
        if len(p): ok=(abs(a[:,None]-lc[None]).min(1)<=TOL)&(abs(b[:,None]-lc[None]).min(1)<=TOL); p=np.unique(np.round(p[ok],1))
        lo=lv[lv<=min(80,s[k]/2)]; hi=lv[lv>=max(s[k]-80,s[k]/2)]
        f=lambda L:np.array([x-l for x in p for l in L if abs(x-l)<=LIM],np.float32)
        out.append((f(lo),f(hi),np.array([x for x in p if abs(x)<=LIM],np.float32),np.array([x-s[k] for x in p if abs(x-s[k])<=LIM],np.float32),len(lv)))
    return out
def run(n,parts,prim=None):
    v=A.View(n,parts,prim); R=[]; memo={}
    if v.T is None or len(v.A)<200: return R
    v.bm=bitmap(v.A); v.CC=np.unique(v.C[:,:2],axis=0) if len(v.C) else np.zeros((0,2)); cT=cKDTree(v.CC) if len(v.CC) else None
    for i,(w,h,P,rf) in enumerate(A.allparts(v)):
        if len(P)<4 or w>3500 or min(w,h)<40: continue
        lx,ly=levels(P,(w,h),0),levels(P,(w,h),1)
        for gi,I in enumerate(A.split(P,w,h)):
            G=P[I]; key=(G.tobytes()); pl=memo[key] if key in memo else memo.setdefault(key,places(v,G)); how='holes'
            if not pl and cT is not None: pl=loose(v,G,cT); how='centres'
            if not pl: continue
            q=[(o,A.rnd(t[0]),A.rnd(t[1]),ends(v,(w,h),lx,ly,o,t)) for o,t in pl]
            R.append((v.list[i],gi,(len(I),)+tuple(A.rnd(x) for x in (P[I,0].min(),P[I,1].min(),P[I,0].max(),P[I,1].max())),how,q))
    return R
def check(n,parts):
    "groups whose plate, as drawn in the assembly, only fits after a move: [(part, (points,x0,y0,x1,y1), move, axis)]"
    import boxeval; r=[]
    for p,g,z,how,q in run(n,parts):
        if how!='holes' or z[0]<8: continue
        b=p['bb']; a=boxeval.verdict(q,gap=7,maxpl=4,size=(b[2]-b[0],b[3]-b[1]),z=z)
        if a and a[0]=='moved': r.append((p,z,a[1],a[2]))
    return r
def job(a):
    n,parts,o=a
    try: R=[({k:x[0].get(k) for k in('txt','pn','t','L','W','bb')},)+tuple(x[1:]) for x in run(n,parts)]
    except Exception as e: R=repr(e)
    pickle.dump(R,open(o,'wb')); return n,len(R) if isinstance(R,list) else R
if __name__=='__main__':
    from multiprocessing import Pool
    os.makedirs('/tmp/nn/box',exist_ok=True); D=pickle.load(open('/tmp/full/res/docs3.pkl','rb')); O=pickle.load(open('/tmp/one_2cee1c48f819/res/docs3.pkl','rb')); te=pickle.load(open('/tmp/full/res/pos_model.pkl','rb'))['test']
    J=[('2cee1c48f819',O['2cee1c48f819']['parts']),('4b492895f449',D['4b492895f449']['parts'])]+[(n,D[n]['parts']) for n in te]+[(n,D[n]['parts']) for n in sorted(D) if n not in te and n!='4b492895f449']
    if len(sys.argv)>1: J=J[:int(sys.argv[1])]
    J=[(n,p,'/tmp/nn/box/%s.pkl'%n) for n,p in J if not os.path.exists('/tmp/nn/box/%s.pkl'%n)]
    with Pool(4) as p:
        for n,k in p.imap_unordered(job,J): print(n,k,flush=True)
