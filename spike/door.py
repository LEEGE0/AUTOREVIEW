import pickle,collections,numpy as np,sys,random
sys.path.insert(0,'/tmp/full'); import src
from src import D
ROT=[np.array(m,float) for m in ([[1,0],[0,1]],[[0,-1],[1,0]],[[-1,0],[0,-1]],[[0,1],[-1,0]],[[-1,0],[0,1]],[[1,0],[0,-1]],[[0,1],[1,0]],[[0,-1],[-1,0]])]
def refcircles(n):
    G,T,Dm=pickle.load(open('out/%s.pkl'%n,'rb')); F=src.frames(G); out=[]
    P=pickle.load(open('prim/%s.pkl'%n,'rb')); C=np.array([p[1:4] for p in P if p[0]=='C'],float).reshape(-1,3)
    fr=[]
    for f in F:
        views=[(t[0],t[1],t[2]) for t in T if f[0]<=t[0]<=f[2] and f[1]<=t[1]<=f[3] and 'VIEW' in t[2].upper()]
        k=src.cls([v[2] for v in views]); fr.append((f,k,views))
    pm=np.zeros(len(C),bool)
    for p in D[n]['parts']:
        b=p.get('bb')
        if b: pm|=(C[:,0]>=b[0]-5)&(C[:,0]<=b[2]+5)&(C[:,1]>=b[1]-5)&(C[:,1]<=b[3]+5)
    PM[id(C)]=pm
    return C,fr
PM={}
def match(Pc,A,tol=1.0):
    """Pc: part circles (x,y,d); A: frame circles (x,y,d). returns best (count, R index, t)"""
    best=(0,0,None)
    if not len(A) or not len(Pc): return best
    for ri,R in enumerate(ROT):
        Q=Pc[:,:2]@R.T; votes=collections.Counter()
        for dia in np.unique(np.round(Pc[:,2],1)):
            qi=Q[np.abs(Pc[:,2]-dia)<=0.15]; aj=A[np.abs(A[:,2]-dia)<=0.15][:,:2]
            if not len(aj) or len(aj)>3000: continue
            t=np.round(aj[None]-qi[:,None]).reshape(-1,2)
            for k,c in zip(*np.unique(t,axis=0,return_counts=True)): votes[(k[0],k[1])]+=c
        if votes:
            (t,c)=votes.most_common(1)[0]
            if c>best[0]: best=(int(c),ri,t)
    return best
def work(n,other=None):
    C,fr=refcircles(n)
    if other is not None: C2,fr2=other
    else: C2,fr2=C,fr
    Rf=[f for f,k,v in fr2 if k=='R']; Df=[f for f,k,v in fr2 if k=='D']
    def inside(Fs):
        if not Fs: return np.zeros((0,3))
        m=np.zeros(len(C2),bool)
        for f in Fs: m|=(C2[:,0]>=f[0])&(C2[:,0]<=f[2])&(C2[:,1]>=f[1])&(C2[:,1]<=f[3])
        m&=~PM[id(C2)]; A=C2[m].copy(); A[:,2]*=2; return A
    AR=inside(Rf); AD=inside(Df); out=[]
    for pi,p in enumerate(D[n]['parts']):
        if not p.get('bb') or p['L']<500 or p['W']<250: continue
        bb=p['bb']; m=(C[:,0]>=bb[0]-1)&(C[:,0]<=bb[2]+1)&(C[:,1]>=bb[1]-1)&(C[:,1]<=bb[3]+1); Pc=C[m].copy(); Pc[:,2]*=2
        Pc=Pc[~np.isin(np.round(Pc[:,2],1),(0.5,1.5,2.0))]
        if len(Pc)<6 or len(Pc)>400: continue
        r=match(Pc,AR); d=match(Pc,AD)
        out.append(dict(doc=n,pi=pi,pn=p.get('pn'),L=p['L'],W=p['W'],t=p['t'],n=len(Pc),ref=r[0],des=d[0],rot=r[1],tr=r[2]))
    return out
def job(n): return work(n)
def ctl(args):
    n,m=args; return work(n,refcircles(m))
if __name__=='__main__':
    from multiprocessing import Pool
    docs=sorted(D)
    with Pool(4) as p: O=[o for x in p.imap_unordered(job,docs,chunksize=2) for o in x]
    pickle.dump(O,open('res/door.pkl','wb'))
    random.seed(1); S=random.sample(docs,60); pairs=[(n,random.choice([m for m in docs if m!=n])) for n in S]
    with Pool(4) as p: Cn=[o for x in p.imap_unordered(ctl,pairs,chunksize=2) for o in x]
    pickle.dump(Cn,open('res/door_ctl.pkl','wb'))
    f=lambda X,k:np.array([o[k]/o['n'] for o in X])
    for th in (0.5,0.7,0.9): print('share>=',th,'ref',round(100*(f(O,'ref')>=th).mean(),1),'design',round(100*(f(O,'des')>=th).mean(),1),'control(other drawing ref)',round(100*(f(Cn,'ref')>=th).mean(),1))
    good=[o for o in O if o['ref']/o['n']>=0.7]; print('parts',len(O),'good',len(good),'docs with good',len(set(o['doc'] for o in good)),'of',len(set(o['doc'] for o in O)))
    print(collections.Counter(o['pn'] for o in good).most_common(15))
    print('per doc count of good parts',collections.Counter(collections.Counter(o['doc'] for o in good).values()).most_common(8))
