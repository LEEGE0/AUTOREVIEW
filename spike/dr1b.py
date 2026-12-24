# reverse door check: features drawn in FRONT/REAR VIEW (도어타공도) inside a placed door, missing from the door flat pattern
import pickle,collections,numpy as np,sys
from scipy.spatial import cKDTree
import dv1,dv2,dv7
D=dv1.D; I=40
def grp(n):
    t=D[n]['meta']['typ']; return 'PKI/옥내' if t in('PKI','옥내') else t
def view_feats(box,L,C,bbs):
    x0,y0,x1,y1=box[0]+I,box[1]+I,box[2]-I,box[3]-I
    def inbb(x,y):
        m=np.zeros(len(x),bool)
        for q in bbs: m|=(x>=q[0]-5)&(x<=q[2]+5)&(y>=q[1]-5)&(y<=q[3]+5)
        return m
    mc=(C[:,0]>x0)&(C[:,0]<x1)&(C[:,1]>y0)&(C[:,1]<y1); Cv=C[mc]; Cv=Cv[~inbb(Cv[:,0],Cv[:,1])]
    Cv=Cv[~np.isin(np.round(2*Cv[:,2],1),dv1.MARK)]
    m=(np.minimum(L[:,0],L[:,2])>x0)&(np.maximum(L[:,0],L[:,2])<x1)&(np.minimum(L[:,1],L[:,3])>y0)&(np.maximum(L[:,1],L[:,3])<y1)
    Lp=L[m]; ln=np.hypot(Lp[:,2]-Lp[:,0],Lp[:,3]-Lp[:,1]); k=(ln>=15)&(ln<=400); Lp=Lp[k]; ln=ln[k]
    E={}
    for (a,b,c,d),l in zip(Lp,ln):
        for q in ((round(a,1),round(b,1)),(round(c,1),round(d,1))): E[q]=max(E.get(q,0),l)
    Ev=np.array([(q[0],q[1],v) for q,v in E.items()],float).reshape(-1,3)
    if len(Ev): Ev=Ev[~inbb(Ev[:,0],Ev[:,1])]
    xy=np.vstack([Cv[:,:2],Ev[:,:2]]); kl=[('C',round(2*float(r),1)) for r in Cv[:,2]]+[('E',int(round(float(l)))) for l in Ev[:,2]]
    return xy,kl
def objs(xy,kl,m):
    n=len(xy); par=list(range(n))
    def f(a):
        while par[a]!=a: par[a]=par[par[a]]; a=par[a]
        return a
    for i,j in cKDTree(xy).query_pairs(60): par[f(i)]=f(j)
    g=collections.defaultdict(list)
    for i in range(n): g[f(i)].append(i)
    out=[]
    for idx in g.values():
        c=collections.Counter(kl[i] for i in idx); sig=tuple(sorted((k,min(v,8)) for k,v in c.items()))
        out.append(dict(idx=idx,sig=sig,fr=float(np.mean([m[i] for i in idx]))))
    return out
def openings(a,b):
    """rectangular openings of the door (cut lines a-b in view coords, corners may be rounded): devices drawn inside sit on the mounting plate, not on the door"""
    v=np.abs(a[:,0]-b[:,0])<.5; h=np.abs(a[:,1]-b[:,1])<.5; ln=np.hypot(*(a-b).T); v&=ln>=120; h&=ln>=120
    Vl=[(p[0],min(p[1],q[1]),max(p[1],q[1])) for p,q in zip(a[v],b[v])]; Hl=[(p[1],min(p[0],q[0]),max(p[0],q[0])) for p,q in zip(a[h],b[h])]; out=[]
    for i,(x0,l0,u0) in enumerate(Vl):
        for x1,l1,u1 in Vl:
            if x1-x0<150 or abs(l0-l1)>3 or abs(u0-u1)>3: continue
            for y0,p0,q0 in Hl:
                if not -3<=l0-y0<=90 or p0<x0-3 or q0>x1+3 or (p0-x0)+(x1-q0)>180: continue
                for y1,p1,q1 in Hl:
                    if -3<=y1-u0<=90 and abs(p0-p1)<=3 and abs(q0-q1)<=3: out.append((x0,y0,x1,y1))
    return out
def work(n,X):
    T,L,C,A=dv2.load(n); bbs=[p['bb'] for p in D[n]['parts'] if p.get('bb')]; out=[]
    for x in X:
        a,b,c,r,box=dv7.door_geom(x,L,C,A); G=dv7.tf(x,x['xy']); dk=x['kl']
        xy,kl=view_feats(box,L,C,bbs)
        op=openings(a,b)
        if op and len(xy):
            ins=np.zeros(len(xy),bool)
            for q in op: ins|=(xy[:,0]>q[0]+3)&(xy[:,0]<q[2]-3)&(xy[:,1]>q[1]+3)&(xy[:,1]<q[3]-3)
            xy=xy[~ins]; kl=[k for k,i in zip(kl,ins) if not i]
        if len(xy)==0: out.append((x['doc'],x['pi'],box,xy,kl,[])); continue
        tr=cKDTree(G); d,j=tr.query(xy,k=min(8,len(G)))
        d=np.atleast_2d(d.T).T if d.ndim==1 else d; j=np.atleast_2d(j.T).T if j.ndim==1 else j
        ex=np.zeros(len(xy),bool)
        for i in range(len(xy)):
            for dd,jj in zip(d[i],j[i]):
                if dd<=1.5 and (kl[i][0]=='E' or (dk[jj][0]=='C' and abs(dk[jj][1]-kl[i][1])<=0.2)): ex[i]=True; break
        near=d[:,0]<=25
        ob=objs(xy,kl,ex)
        for o in ob: o['near']=float(near[o['idx']].mean()); o['bb']=(xy[o['idx'],0].min(),xy[o['idx'],1].min(),xy[o['idx'],0].max(),xy[o['idx'],1].max())
        out.append((x['doc'],x['pi'],box,xy,kl,ob))
    return out
# user verdict 2026-12-24 on 12-1..12-3: device mounting patterns that may legitimately differ
USER=[{('C',5.0),('E',136)},{('C',6.0),('E',165)},{('C',6.0),('E',82)}]
if __name__=='__main__':
    conf=pickle.load(open('res/dv8b.pkl','rb')); by=collections.defaultdict(list)
    for x in conf:
        if x['true'] and x['s']>=8 and sum(o['fr']>=.7 and o['kind']!='손잡이' for o in x['ob'])>=2: by[x['doc']].append(x)
    from multiprocessing import Pool
    with Pool(4) as p: R=[r for rr in p.starmap(work,list(by.items()),chunksize=2) for r in rr]
    tot=collections.defaultdict(lambda:[0,0,set()]); own=collections.defaultdict(lambda:[0,0])
    for n,pi,box,xy,kl,ob in R:
        for o in ob:
            k=(grp(n),o['sig']); e=o['fr']>=.7; tot[k][0]+=1; tot[k][1]+=e; tot[k][2].add(n); own[(n,k)][0]+=1; own[(n,k)][1]+=e
    for n,pi,box,xy,kl,ob in R:
        for o in ob:
            k=(grp(n),o['sig']); N=tot[k][0]-own[(n,k)][0]; e=tot[k][1]-own[(n,k)][1]; nd=len(tot[k][2]-{n})
            o['kn']=N; o['ke']=e/N if N else None; known=N>=10 and nd>=3
            if o['fr']>=.7: o['v']='일치'
            elif o['near']>=.5: o['v']='근처에 타공 있음'
            elif known and o['ke']>=.9: o['v']='전개도에 빠짐'
            elif known and o['ke']<.3: o['v']='원래 타공 아닌 기호'
            else: o['v']='근거 부족'
            if o['v']=='전개도에 빠짐' and {k for k,c in o['sig']} in USER: o['v']='도면마다 다름(사용자 판정)'
    pickle.dump(R,open('res/dr1b.pkl','wb'))
    for g in ('PKO','옥외','PKI/옥내','ALL'):
        B=[r for r in R if g=='ALL' or grp(r[0])==g]; O=[o for r in B for o in r[5]]; c=collections.Counter(o['v'] for o in O)
        fl=[r for r in B if any(o['v']=='전개도에 빠짐' for o in r[5])]
        print(g,'doors',len(B),'view objects',len(O),dict(c.most_common()),'| doors flagged',len(fl),'drawings',len({r[0] for r in fl}))
    c=collections.Counter(o['sig'] for r in R for o in r[5] if o['v']=='전개도에 빠짐')
    for k,v in c.most_common(15): print(v,k)
