import pickle,collections,numpy as np,sys
sys.path.insert(0,'/tmp/full'); import gm,hp
from scipy.spatial import cKDTree
def strip(g):
    C=[c for c in g['C'] if round(c[2],1)!=0.5]; return dict(g,C=C)
def isclover(g): return sum(1 for c in g['C'] if round(c[2],1)==0.5)>=6
def diff(p,t,tol=1.0):
    """p: past pattern, t: this part. best flip of p. returns (n_only_this, n_only_past, only_this pts, only_past pts, line_frac)"""
    best=None
    for fx in (0,1):
        for fy in (0,1):
            q=gm.flip(p,fx,fy); P=np.array(q['C'],float).reshape(-1,3); T=np.array(t['C'],float).reshape(-1,3)
            if len(P) and len(T):
                d1,i1=cKDTree(P[:,:2]).query(T[:,:2],p=np.inf); d2,i2=cKDTree(T[:,:2]).query(P[:,:2],p=np.inf)
                a=(d1>tol)|(np.abs(P[i1,2]-T[:,2])>0.2); b=(d2>tol)|(np.abs(T[i2,2]-P[:,2])>0.2)
            else: a=np.ones(len(T),bool); b=np.ones(len(P),bool)
            lf=min(gm.frac(q['L'],t['L'],tol)); r=(int(a.sum())+int(b.sum()),-lf,T[a],P[b],lf)
            if best is None or r[:2]<best[:2]: best=r
    return int(len(best[2])),int(len(best[3])),best[2],best[3],best[4]
def countonly(ot,op,t):
    # 4/6/8 tolerance: only extra/missing holes of a diameter that the other side also has, nothing moved
    if len(ot) and len(op): return False
    X=ot if len(ot) else op
    ds=set(round(c[2],1) for c in t['C'])
    return len(X)<=4 and len(X)%2==0 and all(round(float(d),1) in ds and round(float(d),1) not in (1.5,2.0) for d in X[:,2])
def check(g,others):
    """g: this part (canon). others: list of (doc,geo canon) same 품번 from other drawings."""
    clv=isclover(g)
    if clv: g=strip(g); others=[(m,strip(t)) for m,t in others]
    N=len(others); R=dict(clover=clv,N=N)
    if N<3: return dict(R,st='근거부족',lv=0,why='과거 도면 %d개뿐'%N)
    ss=[(m,t) for m,t in others if hp.same(t,g)]
    if not ss:
        sz=collections.Counter((round(t['w'],1),round(t['h'],1)) for m,t in others); (tw,th),c=sz.most_common(1)[0]
        near=min(sz,key=lambda s:abs(s[0]-g['w'])+abs(s[1]-g['h'])); lv=2 if (N>=5 and c/N>=0.8) else 1
        return dict(R,st='치수',lv=lv,why='과거 %d개 도면에 없던 크기 %gx%g (가장 흔한 크기 %gx%g %d%%, 가장 가까운 크기 %gx%g)'%(N,round(g['w'],1),round(g['h'],1),tw,th,round(100*c/N),near[0],near[1]),nsize=len(sz))
    pats=collections.defaultdict(list)
    for m,t in ss: pats[(tuple(sorted((round(x),round(y),d) for x,y,d in t['C'])),len(t['L']))].append(t)
    best=None; top=max(len(v) for v in pats.values())/len(ss)
    for k,v in pats.items():
        a,b,ot,op,lf=diff(v[0],g); r=(a+b,-lf,len(v),ot,op,v[0])
        if best is None or r[:2]<best[:2]: best=r
    nd,nlf,cnt,ot,op,pat=best; lf=-nlf; R=dict(R,M=len(ss),npat=len(pats),top=top,only_this=ot,only_past=op,pat=pat)
    if nd==0 and lf>=0.999: return dict(R,st='정상',lv=0,why='과거 같은 크기 %d개 중 %d개와 일치'%(len(ss),cnt))
    if nd==0:
        lv=2 if (len(ss)>=5 and len(pats)==1) else 1 if lf<0.9 else 0
        return dict(R,st='외형' if lv else '정상',lv=lv,why='타공은 같고 외형선이 %d%%만 일치 (과거 같은 크기 %d개, 형상 %d종)'%(round(100*lf),len(ss),len(pats)))
    if countonly(ot,op,g): return dict(R,st='정상',lv=0,why='타공 수만 다름(4·6·8타 허용): %+d개'%(len(ot)-len(op)))
    marks=sum(round(float(d),1) in (1.5,2.0) for d in list(ot[:,2])+list(op[:,2])); lv=2 if (len(ss)>=5 and top>=0.8) else 1
    return dict(R,st='타공',lv=lv,why='과거 같은 크기 %d개(형상 %d종) 어느 것과도 다름. 가장 가까운 것과 비교해 이 도면에만 있는 원 %d개, 없는 원 %d개%s'%(len(ss),len(pats),len(ot),len(op),' (절곡 마킹 %d개 포함)'%marks if marks else ''))
OCC=None
def load():
    global OCC
    if OCC is None:
        occ=pickle.load(open('/tmp/full/res/gocc.pkl','rb')); OCC={pn:[(n,hp.canon(g)) for n,g in v] for pn,v in occ.items()}
    return OCC
def review_doc(n):
    O=load(); out=[]
    for pn,v in O.items():
        mine=[g for m,g in v if m==n]
        if not mine: continue
        others=[(m,g) for m,g in v if m!=n]
        for g in mine: out.append(dict(check(g,others),pn=pn,g=g,doc=n))
    return out
if __name__=='__main__':
    from multiprocessing import Pool
    D=pickle.load(open('/tmp/full/res/docs3.pkl','rb')); load()
    with Pool(4) as p: RES=dict(zip(sorted(D),p.map(review_doc,sorted(D),chunksize=4)))
    slim={n:[{k:v for k,v in r.items() if k not in ('pat',)} for r in rs] for n,rs in RES.items()}
    pickle.dump(slim,open('/tmp/full/res/review.pkl','wb'))
    allr=[r for rs in RES.values() for r in rs]; c=collections.Counter((r['st'],r['lv']) for r in allr); print(len(allr),sorted(c.items(),key=lambda x:-x[1]))
    per=[sum(r['lv']==2 for r in rs) for rs in RES.values()]; per1=[sum(r['lv']==1 for r in rs) for rs in RES.values()]
    print('strong flags per drawing: mean',np.mean(per),'median',np.median(per),'max',max(per),'zero',sum(x==0 for x in per),'| weak mean',np.mean(per1))
    ty=collections.defaultdict(list)
    for n,rs in RES.items(): ty[D[n]['meta']['typ']].append((sum(r['lv']==2 for r in rs),sum(r['lv']==1 for r in rs),len(rs)))
    for t,v in ty.items(): a=np.array(v); print(t,len(v),'strong/drawing',round(a[:,0].mean(),1),'weak',round(a[:,1].mean(),1),'named parts',round(a[:,2].mean(),1))
