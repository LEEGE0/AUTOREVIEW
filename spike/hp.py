import pickle,sys,collections,math,random
import numpy as np
from scipy.spatial import cKDTree
sys.path.insert(0,'/tmp/full'); import gm
from multiprocessing import Pool
TOL=1.0
def canon(g):
    P=[(x,y) for x,y,d in g['C']] or [(x1,y1) for x1,y1,x2,y2 in g['L']]+[(x2,y2) for x1,y1,x2,y2 in g['L']]
    if not P: return g
    cx=sum(p[0] for p in P)/len(P); cy=sum(p[1] for p in P)/len(P)
    return gm.flip(g,cx>g['w']/2+0.3,cy>g['h']/2+0.3)
def mv(x,a,b,m):
    x=np.asarray(x,float)
    if m==0:
        d=b-a; return np.where(x<a/2-0.6,x,np.where(x>a/2+0.6,x+d,x+d/2))
    if m==1: return x
    if m==2: return x+(b-a)
    if m==3: return x+(b-a)/2
    return x*b/a
NM=5
def pts(g):
    C=np.array(g['C'],float).reshape(-1,3); L=np.array(g['L'],float).reshape(-1,4); A=np.array(g['A'],float).reshape(-1,5)
    return C,L,A
def learn(t,others,usemodes=True):
    """per-point anchor modes for template t using other instances (different size). returns modes arrays"""
    C,L,A=pts(t); nc,nl,na=len(C),len(L),len(A)
    # point table: circles(x,y,key d), line endpoints, arc centers (key r)
    X=np.concatenate([C[:,0],L[:,0],L[:,2],A[:,0]]); Y=np.concatenate([C[:,1],L[:,1],L[:,3],A[:,1]])
    K=np.concatenate([C[:,2],np.full(2*nl,-1.0),-10-A[:,2]])
    n=len(X); votes=np.zeros((n,NM,NM))
    if usemodes:
        for u in others:
            dw=abs(u['w']-t['w'])>0.3; dh=abs(u['h']-t['h'])>0.3
            if not (dw or dh): continue
            Cu,Lu,Au=pts(u)
            U=np.concatenate([np.c_[Cu[:,0],Cu[:,1],Cu[:,2]*50],np.c_[Lu[:,0],Lu[:,1],np.full(len(Lu),-50.)],np.c_[Lu[:,2],Lu[:,3],np.full(len(Lu),-50.)],np.c_[Au[:,0],Au[:,1],(-10-Au[:,2])*50]]) if len(Cu)+len(Lu)+len(Au) else np.zeros((0,3))
            if not len(U): continue
            tr=cKDTree(U)
            for mx in range(NM if dw else 1):
                xx=mv(X,t['w'],u['w'],mx)
                for my in range(NM if dh else 1):
                    yy=mv(Y,t['h'],u['h'],my)
                    d,_=tr.query(np.c_[xx,yy,K*50],p=np.inf); ok=(d<=TOL)
                    if not dw: votes[:,:,my]+=ok[:,None]/NM
                    elif not dh: votes[:,mx,:]+=ok[:,None]/NM
                    else: votes[:,mx,my]+=ok
    # preference: mode 0 wins ties
    pref=np.zeros((NM,NM)); pref[0,:]+=0.01; pref[:,0]+=0.01
    ninf=sum(1 for u in others if abs(u['w']-t['w'])>0.3 or abs(u['h']-t['h'])>0.3) if usemodes else 0
    # rigid lines: horizontal line endpoints share y-mode, vertical share x-mode
    L1=slice(nc,nc+nl); L2=slice(nc+nl,nc+2*nl)
    if nl:
        hz=np.abs(L[:,1]-L[:,3])<0.05; vt=np.abs(L[:,0]-L[:,2])<0.05
        a=votes[L1].copy(); b2=votes[L2].copy()
        sy=(a.sum(1)+b2.sum(1))[:,None,:]/NM   # shared y evidence
        sx=(a.sum(2)+b2.sum(2))[:,:,None]/NM
        for V in (votes[L1],votes[L2]):
            V[hz]+=sy[hz]*3; V[vt]+=sx[vt]*3
    v=(votes+pref).reshape(n,-1); b=v.argmax(1); sup=votes.reshape(n,-1).max(1)
    raw=sup.copy()
    if nl: raw[L1]=np.maximum(a.reshape(nl,-1).max(1),b2.reshape(nl,-1).max(1)); raw[L2]=raw[L1]
    keep=np.ones(n,bool)
    import os
    TH=float(os.environ.get("KEEP","0"))
    if ninf>=3 and TH>0: keep=raw>=TH*ninf
    return b//NM,b%NM,(nc,nl,na),keep
def warp(t,w,h,modes):
    MX,MY,(nc,nl,na),keep=modes; C,L,A=pts(t); a,b=t['w'],t['h']
    def ap(x,m,s,S):
        out=np.array(x,float)
        for k in range(NM):
            sel=m==k
            if sel.any(): out[sel]=mv(x[sel],s,S,k)
        return out
    o=0; Cx=ap(C[:,0],MX[o:o+nc],a,w); Cy=ap(C[:,1],MY[o:o+nc],b,h); o+=nc
    L1x=ap(L[:,0],MX[o:o+nl],a,w); L1y=ap(L[:,1],MY[o:o+nl],b,h); o+=nl
    L2x=ap(L[:,2],MX[o:o+nl],a,w); L2y=ap(L[:,3],MY[o:o+nl],b,h); o+=nl
    Ax=ap(A[:,0],MX[o:o+na],a,w); Ay=ap(A[:,1],MY[o:o+na],b,h)
    kc=keep[:nc]; kl=keep[nc:nc+nl]; ka=keep[nc+2*nl:]
    Ls=[]
    for p,kk in zip(zip(L1x,L1y,L2x,L2y),kl):
        if not kk: continue
        p=tuple(round(float(v),2) for v in p); q=(p[0],p[1]),(p[2],p[3])
        if q[0]>q[1]: q=q[1],q[0]
        if q[0]!=q[1]: Ls.append(q[0]+q[1])
    return dict(C=[(round(float(x),2),round(float(y),2),d) for (x,y,d),kk in zip(zip(Cx,Cy,C[:,2]),kc) if kk],L=Ls,A=[(round(float(x),2),round(float(y),2),r,a0,a1) for (x,y,(r,a0,a1)),kk in zip(zip(Ax,Ay,A[:,2:]),ka) if kk],w=w,h=h)
def same(a,b): return abs(a['w']-b['w'])<=0.5 and abs(a['h']-b['h'])<=0.5
def choose(w,h,train):
    """train: list of (doc,date,g). returns template index, case"""
    ss=[i for i,(n,dt,g) in enumerate(train) if abs(g['w']-w)<=0.5 and abs(g['h']-h)<=0.5]
    if ss:
        # most common pattern among same-size; signature = rounded hole set + line count
        sig=lambda g:(tuple(sorted((round(x),round(y),d) for x,y,d in g['C'])),len(g['L']))
        cnt=collections.Counter(sig(train[i][2]) for i in ss)
        best=max(ss,key=lambda i:(cnt[sig(train[i][2])],train[i][1])); return best,'same',cnt[sig(train[best][2])]/len(ss)
    best=min(range(len(train)),key=lambda i:(abs(train[i][2]['w']-w)+abs(train[i][2]['h']-h),-int(train[i][1] or 0)))
    return best,'warp',0.0
def predict(w,h,train,rng):
    ti,case,share=choose(w,h,train); t=train[ti][2]
    others=[g for i,(n,dt,g) in enumerate(train) if i!=ti]
    if len(others)>10: others=rng.sample(others,10)
    if case=='same': modes=None; pred=t
    else:
        modes=learn(t,others); pred=warp(t,w,h,modes)
    # training consistency: can the same procedure reproduce other training instances?
    chk=[g for g in others][:6]; ok=0
    if case!='same' and modes is None: pass
    for u in chk:
        if same(u,t): p=t
        else:
            if modes is None: modes=learn(t,others)
            p=warp(t,u['w'],u['h'],modes)
        r=gm.compare(p,u,TOL); ok+=(r[0] and r[1])
    cons=ok/len(chk) if chk else 0.0
    return pred,case,cons,len(train),share
def verdict(cons,n): return 'G' if cons>=0.95 and n>=4 else 'W' if cons>=0.8 and n>=3 else 'R'
def work(item):
    pn,v=item; rng=random.Random(hash(pn)&0xffff); out=[]
    v=[(n,dt,canon(g)) for n,dt,g in v]
    for i,(n,dt,g) in enumerate(v):
        train=[x for x in v if x[0]!=n]
        if not train: out.append(dict(pn=pn,doc=n,case='none')); continue
        pred,case,cons,nt,share=predict(g['w'],g['h'],train,rng)
        r=gm.compare(pred,g,TOL)
        # baseline: nearest/same-size template unwarped
        ti,_,_=choose(g['w'],g['h'],train); b=gm.compare(train[ti][2],g,TOL) if case=='warp' else r
        out.append(dict(pn=pn,doc=n,case=case,cons=cons,nt=nt,share=share,v=verdict(cons,nt),hole=r[0],line=r[1],hf=r[2],lf=r[3],b_hole=b[0],b_line=b[1],nc=len(g['C'])))
    return out
if __name__=='__main__':
    occ=pickle.load(open('/tmp/full/res/gocc.pkl','rb')); D=pickle.load(open('/tmp/full/res/docs3.pkl','rb'))
    items=[(pn,[(n,D[n]['meta']['date'],g) for n,g in v]) for pn,v in occ.items()]
    items.sort(key=lambda x:-len(x[1]))
    with Pool(4) as p: R=[r for o in p.imap_unordered(work,items,chunksize=4) for r in o]
    pickle.dump(R,open('/tmp/full/res/hp.pkl','wb'))
    N=len(R); P=[r for r in R if r['case']!='none']; m=lambda k,s:round(100*np.mean([x[k] for x in s]),1) if s else None
    print('all',N,'predictable',len(P))
    for nm,s in (('all',P),('same',[r for r in P if r['case']=='same']),('warp',[r for r in P if r['case']=='warp'])):
        print(nm,len(s),'hole',m('hole',s),'line',m('line',s),'both',round(100*np.mean([x['hole'] and x['line'] for x in s]),1),'baseline hole',m('b_hole',s),'line',m('b_line',s))
    for v in 'GWR':
        s=[r for r in P if r['v']==v]; print(v,len(s),round(100*len(s)/N,1),'hole',m('hole',s),'both',round(100*np.mean([x['hole'] and x['line'] for x in s]),1))
