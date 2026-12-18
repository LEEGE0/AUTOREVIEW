import pickle,collections,numpy as np,sys
sys.path.insert(0,'/tmp/full'); import bend,door
from door import D,ROT
X=pickle.load(open('res/doorloc.pkl','rb')); R={(o['doc'],o['pi']):o for o in pickle.load(open('res/door2.pkl','rb'))}
bydoc=collections.defaultdict(list)
for x in X: bydoc[x[0]].append(x)
def work(n):
    P=pickle.load(open('prim/%s.pkl'%n,'rb')); C=np.array([p[1:4] for p in P if p[0]=='C'],float).reshape(-1,3); out=[]
    for x in bydoc[n]:
        o=R[(n,x[1])]; bb=D[n]['parts'][x[1]]['bb']; Rm=ROT[o['rot']]
        m=(C[:,0]>=bb[0]-1)&(C[:,0]<=bb[2]+1)&(C[:,1]>=bb[1]-1)&(C[:,1]<=bb[3]+1)
        M=C[m]; M=M[np.isin(np.round(M[:,2]*2,1),(1.5,2.0))]
        # map marks into view coords
        q=M[:,:2]@Rm.T+np.array(o['tr']); x0,y0,x1,y1=x[4]; w=x1-x0; h=y1-y0
        loc=[(a-x0,b-y0,2.0) for a,b in q]
        Xl=bend.lines(loc,0,h); Yl=bend.lines(loc,1,w)
        bl=dict(l=[v for v in Xl if v<w*0.3],r=[w-v for v in Xl if v>w*0.7],b=[v for v in Yl if v<h*0.3],t=[h-v for v in Yl if v>h*0.7])
        out.append((x,bl))
    return out
if __name__=='__main__':
    from multiprocessing import Pool
    with Pool(4) as p: Y=[o for x in p.imap_unordered(work,list(bydoc),chunksize=2) for o in x]
    pickle.dump(Y,open('res/doorloc2.pkl','wb'))
    for th in (2.0,3.2):
        S=[y for y in Y if y[0][2]==th]; c=collections.Counter(); nb=collections.Counter(); hit=0; tot=0; allhit=0
        for x,bl in S:
            k=0
            for s in 'lrbt':
                nb[len(bl[s])]+=1; inw=-x[5][s]; tot+=1; ok=False
                for b in bl[s]:
                    for v in inw:
                        d=round(b-v,1)
                        if abs(d)<=6: c[d]+=1
                        if -0.5<=d<=4.5: ok=True
                if not bl[s] and len(inw) and np.abs(inw).min()<=0.5: ok=True
                hit+=ok; k+=ok
            allhit+=(k==4)
        print(th,len(S),'bend lines per side',nb.most_common(5)); print(' diff bend-viewline',[(k,v) for k,v in sorted(c.most_common(14))]); print(' side explained',round(100*hit/tot,1),'all 4',round(100*allhit/len(S),1))
