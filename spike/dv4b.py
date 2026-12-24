# re-place doors: the placed door rectangle must sit on a drawn door leaf (edges), not only on matching cutouts
import pickle,collections,numpy as np,sys
from scipy.spatial import cKDTree
import dv1,dv2,dv4
D=dv1.D; dv1.TRY=12; ET=45
def cover(S,c,k,a,b,tol=ET):
    s=S[np.abs(S[:,k]-c)<=tol]
    if not len(s): return 0.
    lo=np.maximum(np.minimum(s[:,1-k],s[:,3-k]),a); hi=np.minimum(np.maximum(s[:,1-k],s[:,3-k]),b); t=0; e=a
    for p,q in sorted(zip(lo,hi)):
        if q>p and q>e: t+=q-max(p,e); e=q
    return t/(b-a)
def edges(V,H,box):
    x0,y0,x1,y1=box; return [cover(V,x0,0,y0,y1),cover(V,x1,0,y0,y1),cover(H,y0,1,x0,x1),cover(H,y1,1,x0,x1)]
def work(n,X):
    T,L,C,A=dv2.load(n); bbs=[p['bb'] for p in D[n]['parts'] if p.get('bb')]; V=dv1.views(n,T,L,C); vl=[]; out=[]
    for k,b in V:
        P=dv2.pts(L,C,A,b,maxlen=400); m=np.zeros(len(P),bool)
        for q in bbs: m|=(P[:,0]>=q[0]-5)&(P[:,0]<=q[2]+5)&(P[:,1]>=q[1]-5)&(P[:,1]<=q[3]+5)
        s=L[(np.maximum(L[:,0],L[:,2])>=b[0]-200)&(np.minimum(L[:,0],L[:,2])<=b[2]+200)&(np.maximum(L[:,1],L[:,3])>=b[1]-200)&(np.minimum(L[:,1],L[:,3])<=b[3]+200)]
        vl.append((dv1.feats_view(b,L,C,bbs),cKDTree(P[~m]) if (~m).any() else None,s[np.abs(s[:,0]-s[:,2])<.5],s[np.abs(s[:,1]-s[:,3])<.5]))
    rs=np.random.RandomState(0)
    for x in X:
        bb=D[n]['parts'][x['pi']]['bb']; hw,hh=(bb[2]-bb[0])/2,(bb[3]-bb[1])/2; Cp,Ep=dv4.feats_part(bb,L,C); XY=np.vstack([Cp[:,:2],Ep[:,:2]]); al=[]
        for vi,(k,b) in enumerate(V):
            (Cv,Ev),tree,Vv,Hh=vl[vi]; c=[]; dv1.place(Cp,np.ones(len(Cp),bool),Ep[:,:2],Cv,Ev,b,hw,hh,allc=c)
            for o in c:
                W,H=(hw,hh) if o[1]%2==0 else (hh,hw); box=(o[3]-W,o[4]-H,o[3]+W,o[4]+H); e=edges(Vv,Hh,box); cov=float((tree.query(dv1.tr(XY,o[1],o[2])+[o[3],o[4]])[0]<=25).sum()) if tree else 0
                al.append((sum(v>=.5 for v in e),o[0]+.5*cov,vi,o,e,box))
        if not al: continue
        top=max(a[3][0] for a in al); ok=[a for a in al if a[3][0]>=max(5,top*.5)]
        if not ok: out.append(None); continue
        best=max(ok,key=lambda a:(a[0]>=3,a[1])); o=best[3]
        box=best[5]; sh=rs.uniform(150,600,2)*rs.choice([-1,1],2); ce=edges(vl[best[2]][2],vl[best[2]][3],(box[0]+sh[0],box[1]+sh[1],box[2]+sh[0],box[3]+sh[1]))
        y=dict(x); y.update(ob0=x.get('ob'),s=o[0],vi=best[2],view=V[best[2]][0],pl=o[1:5],m=list(o[5])+list(o[6]),xy=XY.round(1),ne=best[0],e=best[4],ctl=sum(v>=.5 for v in ce),oldpl=x['pl'],oldvi=x['vi']); out.append(y)
    return n,[y for y in out if y]
if __name__=='__main__':
    conf=pickle.load(open('res/dv8.pkl','rb')); by=collections.defaultdict(list)
    for x in conf: by[x['doc']].append({k:v for k,v in x.items() if k!='ob'})
    from multiprocessing import Pool
    with Pool(4) as p: R=p.starmap(work,sorted(by.items(),key=lambda z:-len(z[1])),chunksize=1)
    pickle.dump(R,open('res/dv4b.pkl','wb')); Y=[y for r in R for y in r[1]]
    print('doors',len(Y),'edges',sorted(collections.Counter(y['ne'] for y in Y).items()),'control',sorted(collections.Counter(y['ctl'] for y in Y).items()))
    mv=[y for y in Y if y['oldvi']!=y['vi'] or y['oldpl'][:2]!=y['pl'][:2] or np.hypot(y['oldpl'][2]-y['pl'][2],y['oldpl'][3]-y['pl'][3])>5]
    print('moved',len(mv),'was verified',sum(bool(y['true']) for y in Y),'of those >=3 edges',sum(bool(y['true']) and y['ne']>=3 for y in Y))
