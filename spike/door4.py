import pickle,collections,numpy as np,sys,zlib
sys.path.insert(0,'/tmp/full'); import src,door
from door import D,ROT
R=pickle.load(open('res/door2.pkl','rb')); bydoc=collections.defaultdict(list)
for o in R: bydoc[o['doc']].append(o)
def work(n):
    G,T,Dm=pickle.load(open('out/%s.pkl'%n,'rb')); F=src.frames(G)
    Rf=[f for f in F if src.cls([t[2] for t in T if f[0]<=t[0]<=f[2] and f[1]<=t[1]<=f[3] and 'VIEW' in t[2].upper()])=='R']
    P=pickle.load(open('prim/%s.pkl'%n,'rb')); names={r[11]:r[0] for r in pickle.load(open('ins/%s.pkl'%n,'rb'))}
    Cs=[p for p in P if p[0]=='C']; C=np.array([p[1:4] for p in Cs],float).reshape(-1,3); S=[names.get(p[4],'-') if p[4] else '-' for p in Cs]
    m=np.zeros(len(C),bool)
    for f in Rf: m|=(C[:,0]>=f[0])&(C[:,0]<=f[2])&(C[:,1]>=f[1])&(C[:,1]<=f[3])
    for p_ in D[n]['parts']:
        b=p_.get('bb')
        if b: m&=~((C[:,0]>=b[0]-5)&(C[:,0]<=b[2]+5)&(C[:,1]>=b[1]-5)&(C[:,1]<=b[3]+5))
    idx=np.where(m)[0]; A=C[idx].copy(); A[:,2]*=2; out=[]
    for o in bydoc[n]:
        p=D[n]['parts'][o['pi']]; bb=p['bb']; mm=(C[:,0]>=bb[0]-1)&(C[:,0]<=bb[2]+1)&(C[:,1]>=bb[1]-1)&(C[:,1]<=bb[3]+1); Pc=C[mm].copy(); Pc[:,2]*=2
        Pc=Pc[~np.isin(np.round(Pc[:,2],1),(0.5,1.5,2.0))]
        Rm=ROT[o['rot']]; t=np.array(o['tr']); Q=Pc[:,:2]@Rm.T+t
        cr=np.array([[bb[0],bb[1]],[bb[2],bb[3]]])@Rm.T+t; x0,y0=cr.min(0); x1,y1=cr.max(0)
        sel=(A[:,0]>=x0)&(A[:,0]<=x1)&(A[:,1]>=y0)&(A[:,1]<=y1); ins=A[sel]; nm=[S[i] for i in idx[sel]]
        if len(ins) and len(Q):
            d=np.abs(ins[:,None,:2]-Q[None]).max(-1); j=d.argmin(1); hit=(d.min(1)<=1.5)&(np.abs(Pc[j,2]-ins[:,2])<=0.2)
        else: hit=np.zeros(len(ins),bool)
        edge=np.minimum.reduce([ins[:,0]-x0,x1-ins[:,0],ins[:,1]-y0,y1-ins[:,1]]) if len(ins) else np.array([])
        out.append((n,o['pi'],[(round(float(a[2]),1),k,bool(e<=60),bool(h)) for a,k,e,h in zip(ins,nm,edge,hit)],len(Q)))
    return out
if __name__=='__main__':
    from multiprocessing import Pool
    with Pool(4) as p: X=[o for x in p.imap_unordered(work,list(bydoc),chunksize=2) for o in x]
    pickle.dump(X,open('res/door4.pkl','wb'))
    fold=lambda n:zlib.crc32(n.encode())%5
    st=[collections.defaultdict(lambda:[0,0]) for _ in range(5)]
    for n,pi,cs,nq in X:
        for k in range(5):
            if fold(n)!=k:
                for d,nm,e,h in cs:
                    for key in ((d,nm,e),(d,nm),(d,)): st[k][key][0]+=1; st[k][key][1]+=h
    def prob(k,d,nm,e):
        for key in ((d,nm,e),(d,nm),(d,)):
            a,b=st[k].get(key,(0,0))
            if a>=15: return b/a
        return 0
    for th in (0.5,0.7,0.9):
        tp=fp=fn=0; exact=0
        for n,pi,cs,nq in X:
            k=fold(n); pred=[h for d,nm,e,h in cs if prob(k,d,nm,e)>=th]; t_=sum(pred); tp+=t_; fp+=len(pred)-t_; fn+=nq-t_; exact+=(len(pred)==t_==nq)
        print('threshold',th,'precision',round(100*tp/(tp+fp),1),'recall (of all part holes incl. edge)',round(100*tp/(tp+fn),1),'parts with every hole right',round(100*exact/len(X),1))
