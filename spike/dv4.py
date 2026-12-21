# exact (1.5mm) door check against FRONT/REAR VIEW with learned "which features are drawn true" classes
import pickle,collections,numpy as np,sys
from scipy.spatial import cKDTree
import dv1,dv2
D=dv1.D; I=40
def feats_part(bb,L,C):
    """inner features: circles (x,y,d) and line endpoints (x,y,len) ; coordinates relative to bbox centre"""
    x0,y0,x1,y1=bb
    mc=(C[:,0]>x0+I)&(C[:,0]<x1-I)&(C[:,1]>y0+I)&(C[:,1]<y1-I); Cp=C[mc].copy(); d=np.round(2*Cp[:,2],1); Cp=Cp[~np.isin(d,dv1.MARK)]
    m=(np.minimum(L[:,0],L[:,2])>x0+I)&(np.maximum(L[:,0],L[:,2])<x1-I)&(np.minimum(L[:,1],L[:,3])>y0+I)&(np.maximum(L[:,1],L[:,3])<y1-I)
    Lp=L[m]; ln=np.hypot(Lp[:,2]-Lp[:,0],Lp[:,3]-Lp[:,1]); Lp=Lp[ln>=15]; ln=ln[ln>=15]
    E={}
    for (a,b,c,d_),l in zip(Lp,ln):
        for k in ((round(a,1),round(b,1)),(round(c,1),round(d_,1))): E[k]=max(E.get(k,0),l)
    Ep=np.array([(k[0],k[1],v) for k,v in E.items()],float).reshape(-1,3)
    cx,cy=(x0+x1)/2,(y0+y1)/2; Cp[:,0]-=cx; Cp[:,1]-=cy; Ep[:,0]-=cx; Ep[:,1]-=cy
    return Cp,Ep
def klass(Cp,Ep): return [('C',round(2*float(r),1)) for r in Cp[:,2]]+[('E',int(round(float(l)))) for l in Ep[:,2]]
def match(Cp,Ep,Cv,Ev,vb,hw,hh,tree=None):
    ci=np.ones(len(Cp),bool); al=[]; o=dv1.place(Cp,ci,Ep[:,:2],Cv,Ev,vb,hw,hh,allc=al)
    if o is None or o[0]==0: return None
    if tree is not None and al:
        # tie-break near-equal placements (mirror ambiguity) by how many features have anything drawn nearby
        top=max(c[0] for c in al); XY=np.vstack([Cp[:,:2],Ep[:,:2]]); best=None
        for c in al:
            if c[0]<top-1 or c[0]<top*0.9: continue
            cov=float((tree.query(dv1.tr(XY,c[1],c[2])+[c[3],c[4]])[0]<=25).sum()); sc=c[0]+0.5*cov
            if best is None or sc>best[0]: best=(sc,c)
        o=best[1]
    return o   # (s,a,f,dx,dy,mc,me)
def work(n,mod=None):
    try:
        T,L,C,A=dv2.load(n); bbs=[p['bb'] for p in D[n]['parts'] if p.get('bb')]
        V=dv1.views(n,T,L,C); VF=[(k,b)+dv1.feats_view(b,L,C,bbs) for k,b in V]; res=[]; TR=[]
        for k,b in V:
            P=dv2.pts(L,C,A,b,maxlen=400); m=np.zeros(len(P),bool)
            for q in bbs: m|=(P[:,0]>=q[0]-5)&(P[:,0]<=q[2]+5)&(P[:,1]>=q[1]-5)&(P[:,1]<=q[3]+5)
            TR.append(cKDTree(P[~m]) if (~m).sum() else None)
        for r in dv1.cands(n):
            p=D[n]['parts'][r[1]]; Cp,Ep=feats_part(p['bb'],L,C); nI=len(Cp)+len(Ep)
            rec=dict(doc=n,pi=r[1],pn=r[2],t=r[3],w=r[4],h=r[5],nI=nI,s=0,kl=klass(Cp,Ep),m=None,nv=len(VF))
            best=None
            if nI>=3:
                for vi,(k,b,Cv,Ev) in enumerate(VF):
                    o=match(Cp,Ep,Cv,Ev,b,(p['bb'][2]-p['bb'][0])/2,(p['bb'][3]-p['bb'][1])/2,TR[vi])
                    if o and (best is None or o[0]>best[1][0]): best=(vi,o)
            if best:
                o=best[1]; rec.update(s=o[0],view=VF[best[0]][0],vi=best[0],pl=o[1:5],m=list(o[5])+list(o[6]),xy=np.vstack([Cp[:,:2],Ep[:,:2]]).round(1))
            res.append(rec)
        return n,res
    except Exception as e:
        import traceback; return n,'ERR '+traceback.format_exc()[-400:]
if __name__=='__main__':
    from multiprocessing import Pool
    with Pool(4) as p: R=p.map(work,sorted(D),chunksize=2)
    print('err',[r for r in R if isinstance(r[1],str)][:2]); R=[r for r in R if not isinstance(r[1],str)]
    pickle.dump(R,open('res/dv4.pkl','wb'))
    A=[x for r in R for x in r[1] if x['nv']>0 and x['nI']>=3]; print('doors',len(A))
    conf=[x for x in A if x['m'] is not None and x['s']>=5]; print('placed with >=5 exact features',len(conf))
    K=collections.defaultdict(lambda:[0,0])
    for x in conf:
        for k,m in zip(x['kl'],x['m']): K[k][0]+=1; K[k][1]+=int(m)
    for k,(n_,m) in sorted(K.items(),key=lambda z:-z[1][0])[:45]: print(k,n_,round(100*m/n_,1))
