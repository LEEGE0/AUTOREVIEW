import pickle,collections,numpy as np,sys
sys.path.insert(0,'/tmp/full'); import src,door
from door import D,ROT
R=[o for o in pickle.load(open('res/door2.pkl','rb')) if (o['inner_ok']+o['edge_ok'])/o['n']>=0.7]
bydoc=collections.defaultdict(list)
for o in R: bydoc[o['doc']].append(o)
def lines(n):
    P=pickle.load(open('prim/%s.pkl'%n,'rb')); L=np.array([p[1:5] for p in P if p[0]=='L'],float).reshape(-1,4)
    dx=np.abs(L[:,0]-L[:,2]); dy=np.abs(L[:,1]-L[:,3])
    H=L[(dy<0.01)&(dx>=30)]; V=L[(dx<0.01)&(dy>=30)]
    H=np.c_[H[:,1],np.minimum(H[:,0],H[:,2]),np.maximum(H[:,0],H[:,2])]; V=np.c_[V[:,0],np.minimum(V[:,1],V[:,3]),np.maximum(V[:,1],V[:,3])]
    return H,V   # (pos, lo, hi)
def offs(S,pos,lo,hi,sign):
    """lines parallel near pos overlapping [lo,hi] >=60%; return signed offsets (positive=outward)"""
    ov=np.minimum(S[:,2],hi)-np.maximum(S[:,1],lo); m=(np.abs(S[:,0]-pos)<=90)&(ov>=0.6*(hi-lo))
    return np.unique(np.round((S[m,0]-pos)*sign,1))
def work(n):
    H,V=lines(n); out=[]
    for o in bydoc[n]:
        p=D[n]['parts'][o['pi']]; bb=p['bb']; Rm=ROT[o['rot']]; t=np.array(o['tr'])
        cr=np.array([[bb[0],bb[1]],[bb[2],bb[3]]])@Rm.T+t; x0,y0=cr.min(0); x1,y1=cr.max(0)
        e=dict(l=offs(V,x0,y0,y1,-1),r=offs(V,x1,y0,y1,1),b=offs(H,y0,x0,x1,-1),t=offs(H,y1,x0,x1,1))
        out.append((n,o['pi'],o['t'],o['pn'],(x0,y0,x1,y1),e))
    return out
if __name__=='__main__':
    from multiprocessing import Pool
    with Pool(4) as p: X=[o for x in p.imap_unordered(work,list(bydoc),chunksize=2) for o in x]
    pickle.dump(X,open('res/doorloc.pkl','wb'))
    print(len(X))
    for side in 'lrbt':
        c=collections.Counter()
        for x in X:
            for v in x[5][side]: c[v]+=1
        print(side,'any',round(100*np.mean([len(x[5][side])>0 for x in X]),1),[(k,round(100*v/len(X))) for k,v in c.most_common(14)])
    # nearest inward line (negative offset closest to 0)
    for th in (2.0,3.2):
        c=collections.Counter()
        for x in X:
            if x[2]!=th: continue
            for side in 'lrbt':
                for v in x[5][side]: c[v]+=1
        nn=sum(1 for x in X if x[2]==th)*4
        print('t',th,nn//4,[(k,round(100*v/nn)) for k,v in c.most_common(16)])
