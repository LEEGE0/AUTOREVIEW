# injection test for the door-vs-도어타공도 check
import pickle,collections,numpy as np,sys
from scipy import ndimage
import dv1,dv2
D=dv1.D; BIG=10
def check(pm,VD):
    best=None
    for vi,vd in enumerate(VD):
        o=dv2.place(pm,vd)
        if o[0]>=0 and (best is None or o[0]>best[1][0]): best=(vi,o)
    if not best: return None
    vi,(v,a,f,iy,ix)=best; g=dv2.orient(pm,a,f); lab,nl=dv2.objects(g); vd=np.pad(VD[vi],40); sub=vd[iy+40:iy+40+g.shape[0],ix+40:ix+40+g.shape[1]]
    return [(int((lab==i).sum()),float(sub[lab==i].mean())) for i in range(1,nl+1)]
def bad(ob): return sum(1 for n,c in ob if n>=BIG and c<.5)
def work(n,dil):
    T,L,C,A=dv2.load(n); bbs=[p['bb'] for p in D[n]['parts'] if p.get('bb')]
    V=dv1.views(n,T,L,C); VD=[ndimage.binary_dilation(dv2.viewmask(b,L,C,A,bbs),iterations=dil) for k,b in V]
    rs=np.random.RandomState(abs(hash(n))%2**31); out=[]
    if not VD: return out
    for r in dv1.cands(n):
        p=D[n]['parts'][r[1]]; pm=dv2.partmask(p['bb'],L,C,A)
        if pm.sum()<3: continue
        ob=check(pm,VD)
        if ob is None: continue
        rec=dict(doc=n,pi=r[1],base=bad(ob),nbig=sum(1 for q,c in ob if q>=BIG))
        lab,nl=dv2.objects(pm); big=[i for i in range(1,nl+1) if (lab==i).sum()>=BIG]
        if rec['base']==0 and big:
            i=big[rs.randint(len(big))]; m=lab==i; ys,xs=np.where(m); H,W=pm.shape
            for name,sh in (('m30',3),('m50',5),('m100',10),('m200',20)):
                ok=False
                for t in range(20):
                    ang=rs.rand()*2*np.pi; dy=int(round(sh*np.sin(ang))); dx=int(round(sh*np.cos(ang)))
                    y2=ys+dy; x2=xs+dx
                    if y2.min()<5 or y2.max()>=H-5 or x2.min()<5 or x2.max()>=W-5: continue
                    g=pm.copy(); g[m]=False
                    if ndimage.binary_dilation(g,iterations=3)[y2,x2].any(): continue
                    g[y2,x2]=True; ok=True; break
                if ok: rec[name]=bad(check(g,VD))>0
            # add: copy object to a free random place
            for t in range(40):
                dy=rs.randint(-H,H); dx=rs.randint(-W,W); y2=ys+dy; x2=xs+dx
                if y2.min()<5 or y2.max()>=H-5 or x2.min()<5 or x2.max()>=W-5: continue
                if ndimage.binary_dilation(pm,iterations=6)[y2,x2].any(): continue
                g=pm.copy(); g[y2,x2]=True; rec['add']=bad(check(g,VD))>0; break
        out.append(rec)
    return out
if __name__=='__main__':
    from multiprocessing import Pool
    dil=int(sys.argv[1]); rs=np.random.RandomState(1); ns=sorted(D); ns=[ns[i] for i in rs.permutation(len(ns))[:int(sys.argv[2])]]
    with Pool(4) as p: R=p.starmap(work,[(n,dil) for n in ns],chunksize=1)
    A=[x for r in R for x in r]; pickle.dump(A,open('res/dv3_%d.pkl'%dil,'wb'))
    for T in (('PKO',),('옥외',),('PKI','옥내'),('PKO','옥외','PKI','옥내')):
        B=[x for x in A if D[x['doc']]['meta']['typ'] in T]
        if not B: continue
        s='dil%d %s doors %d clean(no flag) %.1f |'%(dil,'+'.join(T),len(B),100*np.mean([x['base']==0 for x in B]))
        for k in ('m30','m50','m100','m200','add'):
            v=[x[k] for x in B if k in x]; s+=' %s %.1f (n=%d)'%(k,100*np.mean(v) if v else 0,len(v))
        print(s)
