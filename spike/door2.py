import pickle,collections,numpy as np,sys
sys.path.insert(0,'/tmp/full'); import src,door
from door import D,ROT
O=pickle.load(open('res/door.pkl','rb')); rows0,cls0=pickle.load(open('res/nopn.pkl','rb')); cl={(r[0],r[1]):c[2] for r,c in zip(rows0,cls0)}
PL0=pickle.load(open('res/plist0.pkl','rb')); key0={(r[0],r[1]):r[2] for r in rows0}
good=[o for o in O if o['ref']/o['n']>=0.7]
bydoc=collections.defaultdict(list)
for o in good: bydoc[o['doc']].append(o)
def work(n):
    C,fr=door.refcircles(n); out=[]
    Rf=[(f,v) for f,k,v in fr if k=='R']
    m=np.zeros(len(C),bool)
    for f,_ in Rf: m|=(C[:,0]>=f[0])&(C[:,0]<=f[2])&(C[:,1]>=f[1])&(C[:,1]<=f[3])
    m&=~door.PM[id(C)]; A=C[m].copy(); A[:,2]*=2
    for o in bydoc[n]:
        p=D[n]['parts'][o['pi']]; bb=p['bb']; mm=(C[:,0]>=bb[0]-1)&(C[:,0]<=bb[2]+1)&(C[:,1]>=bb[1]-1)&(C[:,1]<=bb[3]+1); Pc=C[mm].copy(); Pc[:,2]*=2
        Pc=Pc[~np.isin(np.round(Pc[:,2],1),(0.5,1.5,2.0))]
        R=ROT[o['rot']]; t=np.array(o['tr']); Q=Pc[:,:2]@R.T+t
        d=np.abs(Q[:,None]-A[None,:,:2]).max(-1); ok=(d.min(1)<=1.5)&(np.abs(A[d.argmin(1),2]-Pc[:,2])<=0.2)
        edge=np.minimum.reduce([Pc[:,0]-bb[0],bb[2]-Pc[:,0],Pc[:,1]-bb[1],bb[3]-Pc[:,1]]); inner=edge>60
        c=(np.array([[(bb[0]+bb[2])/2,(bb[1]+bb[3])/2]])@R.T+t)[0]; view=None; bd=1e18
        for f,views in Rf:
            for vx,vy,vt in views:
                dd=abs(vx-c[0])+abs(vy-c[1])
                if dd<bd: bd=dd; view=vt
        # extra outline circles inside mapped part rect that the part lacks
        cr=np.array([[bb[0],bb[1]],[bb[2],bb[3]]])@R.T+t; x0,y0=cr.min(0); x1,y1=cr.max(0)
        ins=A[(A[:,0]>=x0)&(A[:,0]<=x1)&(A[:,1]>=y0)&(A[:,1]<=y1)]
        dd2=np.abs(ins[:,None,:2]-Q[None]).max(-1).min(1) if len(ins) else np.array([])
        out.append(dict(o,view=view,inner_n=int(inner.sum()),inner_ok=int((ok&inner).sum()),edge_n=int((~inner).sum()),edge_ok=int((ok&~inner).sum()),out_in=len(ins),out_extra=int((dd2>1.5).sum()),cls=cl.get((n,o['pi'])),inlist=(key0.get((n,o['pi'])) in PL0[n][0]) if (n,o['pi']) in key0 else None,rot180=o['rot']))
    return out
if __name__=='__main__':
    from multiprocessing import Pool
    with Pool(4) as p: R=[o for x in p.imap_unordered(work,list(bydoc),chunksize=2) for o in x]
    pickle.dump(R,open('res/door2.pkl','wb'))
    print('views',collections.Counter((o['view'] or '').upper().strip() for o in R).most_common(8))
    print('orientation',collections.Counter(o['rot'] for o in R).most_common())
    si=sum(o['inner_ok'] for o in R)/max(1,sum(o['inner_n'] for o in R)); se=sum(o['edge_ok'] for o in R)/max(1,sum(o['edge_n'] for o in R))
    print('inner holes matched',round(100*si,1),'edge holes matched',round(100*se,1),'outline circles in part area not in part',round(100*sum(o['out_extra'] for o in R)/max(1,sum(o['out_in'] for o in R)),1))
    print('all holes matched exactly',round(100*np.mean([o['ref']==o['n'] for o in R]),1))
    print('unnamed class',collections.Counter(o['cls'] for o in R if o['pn'] is None).most_common(),'in predicted list',collections.Counter(o['inlist'] for o in R if o['pn'] is None))
    print('size',np.median([o['L'] for o in R]),np.median([o['W'] for o in R]),'thick',collections.Counter(o['t'] for o in R).most_common(4))
