import pickle,collections,numpy as np,random,sys
sys.path.insert(0,'/tmp/full'); import bend,locate
from locate import D,POS,QOF,GOOD,ROT
def blines(M,ax,span):
    g=collections.defaultdict(list)
    for c in M: g[round(c[ax]*2)/2].append(c)
    out=[]
    for k,v in g.items():
        o=[c[1-ax] for c in v]
        if len(v)>=2 and max(o)-min(o)>=0.35*span: out.append((k,collections.Counter(round(c[2],1) for c in v).most_common(1)[0][0],min(o),max(o)))
    return out
def work(n):
    P=pickle.load(open('prim/%s.pkl'%n,'rb')); bbs=[p['bb'] for p in D[n]['parts'] if p.get('bb')]
    L=np.array([p[1:5] for p in P if p[0]=='L'],float); CC=np.array([p[1:4] for p in P if p[0]=='C'],float).reshape(-1,3)
    if not len(L): return []
    mx=(L[:,0]+L[:,2])/2; my=(L[:,1]+L[:,3])/2; keep=np.ones(len(L),bool)
    for b in bbs: keep&=~((mx>=b[0]-5)&(mx<=b[2]+5)&(my>=b[1]-5)&(my<=b[3]+5))
    L=L[keep]; hz=np.abs(L[:,1]-L[:,3])<0.05; vt=np.abs(L[:,0]-L[:,2])<0.05
    H=np.c_[L[hz,1],np.minimum(L[hz,0],L[hz,2]),np.maximum(L[hz,0],L[hz,2])]; Vv=np.c_[L[vt,0],np.minimum(L[vt,1],L[vt,3]),np.maximum(L[vt,1],L[vt,3])]
    out=[]
    for pi,bl in POS[n][1].items():
        part=D[n]['parts'][pi]; bb=part['bb']; w,h=bb[2]-bb[0],bb[3]-bb[1]
        for b,cs in bl.items():
            q=QOF.get(b,b)
            if q not in GOOD or len(cs)<2 or len(cs)>12: continue
            A=np.array(POS[n][0].get(q,[]))
            if len(A)<2: continue
            sel=(CC[:,0]>=bb[0]-1)&(CC[:,0]<=bb[2]+1)&(CC[:,1]>=bb[1]-1)&(CC[:,1]<=bb[3]+1)
            M=[(x,y,2*r) for x,y,r in CC[sel] if round(2*r,1) in (1.5,2.0)]
            BL=[(0,)+l for l in blines(M,0,h)]+[(1,)+l for l in blines(M,1,w)]   # (axis, coord, dia, lo, hi) absolute coords
            if not BL: continue
            Pp=np.array(cs); cen=np.array([(bb[0]+bb[2])/2,(bb[1]+bb[3])/2])
            for R in ROT:
                Q=Pp@R.T; found=False
                for a in A[:60]:
                    t=a-Q[0]; d=np.abs((Q+t)[:,None]-A[None]).max(-1).min(1)
                    if (d>2).any(): continue
                    found=True; cc=cen@R.T+t
                    for ax,co,dia,lo,hi in BL:
                        p1=np.array([co,lo]) if ax==0 else np.array([lo,co]); p2=np.array([co,hi]) if ax==0 else np.array([hi,co])
                        q1=p1@R.T+t; q2=p2@R.T+t
                        vert=abs(q1[0]-q2[0])<0.01; c=q1[0] if vert else q1[1]; a0,a1=sorted((q1[1],q2[1]) if vert else (q1[0],q2[0]))
                        S=Vv if vert else H; S=S[(np.abs(S[:,0]-c)<=8)&(np.minimum(S[:,2],a1)-np.maximum(S[:,1],a0)>=0.5*(a1-a0))]
                        outward=np.sign(c-(cc[0] if vert else cc[1])) or 1
                        # distance of bend line from nearest flat edge (flange width)
                        fw=min(co-bb[ax],bb[ax+2]-co)
                        for s in S: out.append((n,part['t'],dia,round(float((s[0]-c)*outward),2),round(fw,1)))
                    break
                if found: break
            break
    return out
if __name__=='__main__':
    from multiprocessing import Pool
    docs=sorted(D); random.seed(2); S=random.sample(docs,120)
    with Pool(4) as p: O=[o for x in p.imap_unordered(work,S) for o in x]
    pickle.dump(O,open('res/bendoff.pkl','wb')); print(len(O))
    for dia in (1.5,2.0):
        for t in (1.6,2.0,2.3,3.2):
            v=[o[3] for o in O if o[2]==dia and abs(o[1]-t)<0.05]
            if len(v)>30: print('dia',dia,'t',t,len(v),collections.Counter(np.round(v,1).tolist()).most_common(8))
