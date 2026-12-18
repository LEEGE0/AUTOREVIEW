import pickle,collections,numpy as np,sys,zlib
sys.path.insert(0,'/tmp/full'); import src,door
from door import D,ROT
R=pickle.load(open('res/door2.pkl','rb')); bydoc=collections.defaultdict(list)
for o in R: bydoc[o['doc']].append(o)
def work(n):
    C,fr=door.refcircles(n); Rf=[f for f,k,v in fr if k=='R']; m=np.zeros(len(C),bool)
    for f in Rf: m|=(C[:,0]>=f[0])&(C[:,0]<=f[2])&(C[:,1]>=f[1])&(C[:,1]<=f[3])
    A=C[m].copy(); A[:,2]*=2; out=[]
    for o in bydoc[n]:
        p=D[n]['parts'][o['pi']]; bb=p['bb']; mm=(C[:,0]>=bb[0]-1)&(C[:,0]<=bb[2]+1)&(C[:,1]>=bb[1]-1)&(C[:,1]<=bb[3]+1); Pc=C[mm].copy(); Pc[:,2]*=2
        Pc=Pc[~np.isin(np.round(Pc[:,2],1),(0.5,1.5,2.0))]
        Rm=ROT[o['rot']]; t=np.array(o['tr']); Q=Pc[:,:2]@Rm.T+t
        cr=np.array([[bb[0],bb[1]],[bb[2],bb[3]]])@Rm.T+t; x0,y0=cr.min(0); x1,y1=cr.max(0)
        ins=A[(A[:,0]>=x0+60)&(A[:,0]<=x1-60)&(A[:,1]>=y0+60)&(A[:,1]<=y1-60)]
        inner=(Q[:,0]>=x0+60)&(Q[:,0]<=x1-60)&(Q[:,1]>=y0+60)&(Q[:,1]<=y1-60); Qi=Q[inner]; di=Pc[inner,2]
        if len(ins) and len(Qi):
            d=np.abs(ins[:,None,:2]-Qi[None]).max(-1); j=d.argmin(1); hit=(d.min(1)<=1.5)&(np.abs(di[j]-ins[:,2])<=0.2)
        else: hit=np.zeros(len(ins),bool)
        out.append((n,o['pi'],[(round(float(a[2]),1),bool(h)) for a,h in zip(ins,hit)],len(Qi)))
    return out
if __name__=='__main__':
    from multiprocessing import Pool
    with Pool(4) as p: X=[o for x in p.imap_unordered(work,list(bydoc),chunksize=2) for o in x]
    fold=lambda n:zlib.crc32(n.encode())%5
    # diameter whitelist learned on other folds
    st=[collections.defaultdict(lambda:[0,0]) for _ in range(5)]
    for n,pi,cs,nq in X:
        for k in range(5):
            if fold(n)!=k:
                for d,h in cs: st[k][d][0]+=1; st[k][d][1]+=h
    tp=fp=fn=0; exact=0; tot=0; ex_raw=0
    for n,pi,cs,nq in X:
        W={d for d,(a,b) in st[fold(n)].items() if a>=20 and b/a>=0.8}
        pred=[(d,h) for d,h in cs if d in W]; t_=sum(h for d,h in pred); tp+=t_; fp+=len(pred)-t_; fn+=nq-t_; tot+=1
        exact+= (len(pred)==t_ and t_==nq); ex_raw+=(len(cs)==sum(h for d,h in cs)==nq)
    print('parts',tot,'inner holes from outline with diameter filter: precision',round(100*tp/(tp+fp),1),'recall',round(100*tp/(tp+fn),1),'parts with inner holes exactly right',round(100*exact/tot,1),'(no filter:',round(100*ex_raw/tot,1),')')
    g=collections.defaultdict(lambda:[0,0])
    for n,pi,cs,nq in X:
        for d,h in cs: g[d][0]+=1; g[d][1]+=h
    print('diameter: count, share that is a real hole'); print([(d,a,round(100*b/a)) for d,(a,b) in sorted(g.items(),key=lambda x:-x[1][0])[:16]])
