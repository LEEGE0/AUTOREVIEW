import pickle,collections,numpy as np,random,sys
sys.path.insert(0,'/tmp/full'); import bend
D=pickle.load(open('res/docs3.pkl','rb')); POS=pickle.load(open('res/pos.pkl','rb')); AS=pickle.load(open('res/assoc.pkl','rb'))
GOOD=set(pickle.load(open('res/poschk.pkl','rb'))[0]); QOF={r[0]:r[2] for r in AS if r[1]>=0.4}
ROT=[np.array(m,float) for m in ([[1,0],[0,1]],[[0,-1],[1,0]],[[-1,0],[0,-1]],[[0,1],[-1,0]],[[-1,0],[0,1]],[[1,0],[0,-1]],[[0,1],[1,0]],[[0,-1],[-1,0]])]
def edges_cov(rect,H,Vv):
    # rect: x0,y0,x1,y1 in assembly; H: horizontal lines array (y,xa,xb); V: (x,ya,yb). coverage of each of 4 edges
    x0,y0,x1,y1=rect; cov=[]
    for (c,a,b,L) in ((y0,x0,x1,H),(y1,x0,x1,H),(x0,y0,y1,Vv),(x1,y0,y1,Vv)):
        if b-a<1: cov.append(0); continue
        S=L[np.abs(L[:,0]-c)<=1.5]
        if not len(S): cov.append(0); continue
        lo=np.clip(S[:,1],a,b); hi=np.clip(S[:,2],a,b); seg=sorted(zip(lo,hi)); tot=0; cur=a
        for l,h in seg:
            if h>cur: tot+=h-max(l,cur); cur=h
        cov.append(tot/(b-a))
    return cov
def work(n):
    P=pickle.load(open('prim/%s.pkl'%n,'rb')); bbs=[p['bb'] for p in D[n]['parts'] if p.get('bb')]
    L=np.array([p[1:5] for p in P if p[0]=='L'],float); CC=np.array([p[1:4] for p in P if p[0]=='C'],float).reshape(-1,3)
    if not len(L): return []
    # drop lines inside part bboxes (keep assembly only)
    mx=(L[:,0]+L[:,2])/2; my=(L[:,1]+L[:,3])/2; keep=np.ones(len(L),bool)
    for b in bbs: keep&=~((mx>=b[0]-5)&(mx<=b[2]+5)&(my>=b[1]-5)&(my<=b[3]+5))
    L=L[keep]; hz=np.abs(L[:,1]-L[:,3])<0.05; vt=np.abs(L[:,0]-L[:,2])<0.05
    H=np.c_[L[hz,1],np.minimum(L[hz,0],L[hz,2]),np.maximum(L[hz,0],L[hz,2])]; Vv=np.c_[L[vt,0],np.minimum(L[vt,1],L[vt,3]),np.maximum(L[vt,1],L[vt,3])]
    out=[]; rng=random.Random(1)
    for pi,bl in POS[n][1].items():
        part=D[n]['parts'][pi]
        for b,cs in bl.items():
            q=QOF.get(b,b)
            if q not in GOOD or len(cs)<2 or len(cs)>12: continue
            A=np.array(POS[n][0].get(q,[]))
            if len(A)<2: continue
            Pp=np.array(cs); bb=part['bb']; best=None; nval=0
            sel=(CC[:,0]>=bb[0]-1)&(CC[:,0]<=bb[2]+1)&(CC[:,1]>=bb[1]-1)&(CC[:,1]<=bb[3]+1)
            loc=[(x-bb[0],y-bb[1],2*r) for x,y,r in CC[sel]]; f,X_,Y_=bend.face(loc,bb[2]-bb[0],bb[3]-bb[1]); t_=part['t']
            RECTS=[np.array([[bb[0]+f[0]-e*(f[0]>0),bb[1]+f[1]-e*(f[1]>0)],[bb[0]+f[2]+e*(f[2]<bb[2]-bb[0]),bb[1]+f[3]+e*(f[3]<bb[3]-bb[1])]]) for e in (0,t_/2,t_)]
            if not (X_ or Y_): continue
            for R in ROT:
                Q=Pp@R.T
                for a in A[:60]:
                    t=a-Q[0]; d=np.abs((Q+t)[:,None]-A[None]).max(-1).min(1)
                    if (d>2).any(): continue
                    nval+=1
                    for corners in RECTS:
                        c=corners@R.T+t; rect=(min(c[:,0]),min(c[:,1]),max(c[:,0]),max(c[:,1]))
                        cov=edges_cov(rect,H,Vv); sc=float(np.mean(cov)); ctl=float(np.mean(edges_cov((rect[0]+137,rect[1]+59,rect[2]+137,rect[3]+59),H,Vv)))
                        if best is None or sc>best[0]: best=(sc,ctl,sorted(cov))
                        if best is None or ctl>best[1]: best=(best[0],max(ctl,best[1]),best[2])
            if best: out.append((n,pi,q,nval,best[0],best[1],best[2]))
            break
    return out
if __name__=='__main__':
    from multiprocessing import Pool
    docs=sorted(D); random.seed(2); S=random.sample(docs,80)
    with Pool(4) as p: O=[o for x in p.imap_unordered(work,S) for o in x]
    pickle.dump(O,open('res/locate2.pkl','wb'))
    sc=np.array([o[4] for o in O]); ct=np.array([o[5] for o in O])
    print('parts with a valid transform',len(O),'mean edge coverage',sc.mean().round(3),'control',ct.mean().round(3))
    for th in (0.5,0.75,0.9): print('coverage>=',th,round(100*(sc>=th).mean(),1),'control',round(100*(ct>=th).mean(),1))
    print('two or more full edges',round(100*np.mean([sum(1 for c in o[6] if c>=0.9)>=2 for o in O]),1))
    bq=collections.defaultdict(list)
    for o in O: bq[o[2]].append(o[4])
    for q,v in bq.items(): print(q,len(v),round(float(np.mean(v)),2),round(100*float(np.mean(np.array(v)>=0.75)),1))
