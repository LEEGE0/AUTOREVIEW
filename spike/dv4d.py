# second pass on dv4b: several leaves of the same size can fit equally. Among near-tied places prefer the leaf whose own drawn devices are also explained by the door,
# and mark doors whose leaf belongs to another door (fits it better) or whose handle is drawn on the opposite side.
import pickle,collections,numpy as np
from scipy.spatial import cKDTree
import dv1,dv2,dv4,dv7,dr1b
from dv4b import edges
D=dv1.D; dv1.TRY=12
def geom(bb,L):
    m=(L[:,0]>=bb[0]-1)&(L[:,0]<=bb[2]+1)&(L[:,1]>=bb[1]-1)&(L[:,1]<=bb[3]+1)&(L[:,2]>=bb[0]-1)&(L[:,2]<=bb[2]+1)&(L[:,3]>=bb[1]-1)&(L[:,3]<=bb[3]+1); s=L[m]; c=np.array([(bb[0]+bb[2])/2,(bb[1]+bb[3])/2]); return s[:,:2]-c,s[:,2:]-c
def explained(box,XY,o,ab,L,C,bbs):
    """share of features drawn on the leaf (outside openings of the door) that have door geometry within 25 mm"""
    f=lambda P:dv1.tr(P,o[1],o[2])+[o[3],o[4]]
    xy,kl=dr1b.view_feats(box,L,C,bbs)
    if not len(xy): return 1.,0
    a,b=f(ab[0]),f(ab[1]); keep=np.ones(len(xy),bool)
    for q in dr1b.openings(a,b): keep&=~((xy[:,0]>q[0]+3)&(xy[:,0]<q[2]-3)&(xy[:,1]>q[1]+3)&(xy[:,1]<q[3]-3))
    xy=xy[keep]
    if not len(xy): return 1.,0
    return float((cKDTree(f(XY)).query(xy)[0]<=25).mean()),len(xy)
def work(n,X):
    T,L,C,A=dv2.load(n); bbs=[p['bb'] for p in D[n]['parts'] if p.get('bb')]; V=dv1.views(n,T,L,C); vl=[]; out=[]
    for k,b in V:
        P=dv2.pts(L,C,A,b,maxlen=400); m=np.zeros(len(P),bool)
        for q in bbs: m|=(P[:,0]>=q[0]-5)&(P[:,0]<=q[2]+5)&(P[:,1]>=q[1]-5)&(P[:,1]<=q[3]+5)
        s=L[(np.maximum(L[:,0],L[:,2])>=b[0]-200)&(np.minimum(L[:,0],L[:,2])<=b[2]+200)&(np.maximum(L[:,1],L[:,3])>=b[1]-200)&(np.minimum(L[:,1],L[:,3])<=b[3]+200)]
        vl.append((dv1.feats_view(b,L,C,bbs),cKDTree(P[~m]) if (~m).any() else None,s[np.abs(s[:,0]-s[:,2])<.5],s[np.abs(s[:,1]-s[:,3])<.5]))
    for x in X:
        bb=D[n]['parts'][x['pi']]['bb']; hw,hh=(bb[2]-bb[0])/2,(bb[3]-bb[1])/2; Cp,Ep=dv4.feats_part(bb,L,C); XY=np.vstack([Cp[:,:2],Ep[:,:2]]); al=[]; ab=geom(bb,L)
        for vi,(k,b) in enumerate(V):
            (Cv,Ev),tree,Vv,Hh=vl[vi]; c=[]; dv1.place(Cp,np.ones(len(Cp),bool),Ep[:,:2],Cv,Ev,b,hw,hh,allc=c)
            for o in c:
                if o[0]<5: continue
                W,H=(hw,hh) if o[1]%2==0 else (hh,hw); box=(o[3]-W,o[4]-H,o[3]+W,o[4]+H); e=edges(Vv,Hh,box)
                if sum(v>=.5 for v in e)<3: continue
                near=tree.query(dv1.tr(XY,o[1],o[2])+[o[3],o[4]])[0]<=25; al.append((o[0]+.5*near.sum(),vi,o,e,box))
        if not al: continue
        top=max(a[0] for a in al); al=sorted([a for a in al if a[0]>=.85*top],key=lambda a:-a[0])[:16]
        al=[(a,explained(a[4],XY,a[2],ab,L,C,bbs)) for a in al]; a,(ex,nx)=max(al,key=lambda q:(round(q[1][0],2),q[0][0])); o=a[2]
        y=dict(x); y.update(s=o[0],vi=a[1],view=V[a[1]][0],pl=o[1:5],m=list(o[5])+list(o[6]),ne=sum(v>=.5 for v in a[3]),e=a[3],box=a[4],ex=ex,nex=nx,fwd=a[0]/(1.5*len(XY)),ntie=len(al)); out.append(y)
    # other door explains the same leaf better
    for y in out:
        y['rival']=None
        for z in out:
            if z is y or z['vi']!=y['vi'] or max(abs(p-q) for p,q in zip(z['box'],y['box']))>60: continue
            if z['fwd']+z['ex']>y['fwd']+y['ex']+.1 and z['s']>=5: y['rival']=z['pi']
    # handle on the other side of the leaf
    for y in out:
        y['hside']=False; H=[i for i,k in enumerate(y['kl']) if k[0]=='C' and 29<=k[1]<=32]
        if len(y['kl'])!=len(y['xy']): continue
        G=dv1.tr(y['xy'],*y['pl'][:2])+list(y['pl'][2:]); tree=vl[y['vi']][1]; b=y['box']; cx=(b[0]+b[2])/2
        for i in H:
            g=G[i]; side=min(g[0]-b[0],b[2]-g[0])
            if side<=200 and tree.query(g)[0]>40:
                q=[2*cx-g[0],g[1]-60]; 
                if len(tree.query_ball_point(q,90))>=8: y['hside']=True
    return n,out
if __name__=='__main__':
    R=pickle.load(open('res/dv4b.pkl','rb')); job=[(n,Y) for n,Y in R if Y]
    from multiprocessing import Pool
    with Pool(4) as p: R=p.starmap(work,sorted(job,key=lambda z:-len(z[1])),chunksize=1)
    Y=[y for r in R for y in r[1]]; pickle.dump(R,open('res/dv4d.pkl','wb'))
    print('on leaf',len(Y),'rival',sum(y['rival'] is not None for y in Y),'handle other side',sum(y['hside'] for y in Y))
    pickle.dump([(n,[y for y in ys if y['rival'] is None and not y['hside']]) for n,ys in R],open('res/dv4c.pkl','wb'))
