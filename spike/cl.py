import pickle,re,collections,os,sys,math
PN=re.compile(r'\b([A-Z]{1,4}-\d{1,3}[A-Z0-9]*(?:[- ]\d*[A-Z0-9]+)*)')
TH=re.compile(r'(\d(?:\.\d)?)\s*[tT]\b'); QT=re.compile(r'(\d+)\s*(?:ea|EA|Ea|SET|set)|\*\s*(\d+)')
def clusters(G,gap=12,maxd=3000):
    B=[g for g in G if max(g[2]-g[0],g[3]-g[1])<=maxd]
    par=list(range(len(B)))
    def f(i):
        while par[i]!=i: par[i]=par[par[i]]; i=par[i]
        return i
    cell=200; grid=collections.defaultdict(list)
    for i,b in enumerate(B):
        for cx in range(int((b[0]-gap)//cell),int((b[2]+gap)//cell)+1):
            for cy in range(int((b[1]-gap)//cell),int((b[3]+gap)//cell)+1): grid[(cx,cy)].append(i)
    for L in grid.values():
        for a in range(len(L)):
            i=L[a]; bi=B[i]
            for bb in range(a+1,len(L)):
                j=L[bb]; bj=B[j]
                if bi[0]-gap<=bj[2] and bj[0]-gap<=bi[2] and bi[1]-gap<=bj[3] and bj[1]-gap<=bi[3]:
                    ri,rj=f(i),f(j)
                    if ri!=rj: par[ri]=rj
    C={}
    for i,b in enumerate(B):
        r=f(i); c=C.get(r)
        if c is None: C[r]=[b[0],b[1],b[2],b[3],1,(1 if b[4]=='CIRCLE' else 0)]
        else: c[0]=min(c[0],b[0]);c[1]=min(c[1],b[1]);c[2]=max(c[2],b[2]);c[3]=max(c[3],b[3]);c[4]+=1;c[5]+=(b[4]=='CIRCLE')
    return [c for c in C.values() if c[4]>=4]
def parts(n):
    G,T,D=pickle.load(open('/tmp/spike/out/%s.pkl'%n,'rb')); C=clusters(G); R=[]
    for x,y,t,h in T:
        th=TH.search(t)
        if not th: continue
        best=None;bd=400
        for c in C:
            dx=max(c[0]-x,0,x-c[2]); dy=max(c[1]-y,0,y-c[3]); d=math.hypot(dx,dy)
            if d<bd: bd=d;best=c
        m=PN.search(t); q=QT.search(t)
        if best:
            w,hh=best[2]-best[0],best[3]-best[1]
            R.append(dict(doc=n,pn=m.group(1).strip() if m else None,t=float(th.group(1)),q=int(q.group(1) or q.group(2)) if q else None,L=round(max(w,hh),1),W=round(min(w,hh),1),ne=best[4],nh=best[5],txt=t,d=round(bd)))
        else: R.append(dict(doc=n,pn=m.group(1).strip() if m else None,t=float(th.group(1)),q=None,L=None,W=None,txt=t))
    return R,D
if __name__=='__main__':
    idx=[l.split('|')[0] for l in open('/tmp/spike/index.txt')]
    A={}
    for n in idx: A[n]=parts(n)
    pickle.dump(A,open('/tmp/spike/parts.pkl','wb'))
    tot=sum(len(r) for r,_ in A.values()); ok=sum(1 for r,_ in A.values() for p in r if p['L'])
    print(tot,ok)
