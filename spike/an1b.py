import pickle,re,collections,os,math,sys
sys.path.insert(0,'/tmp/spike'); sys.path.insert(0,'/tmp/full'); import cl,match2
from multiprocessing import Pool
old=pickle.load(open('/tmp/full/res/docs.pkl','rb'))
def vkind(t):
    u=t.upper()
    if 'VIEW' not in u: return None
    if 'FRONT' in u: return 'F'
    if 'SIDE' in u: return 'S'
    if 'BOTTOM' in u: return 'B'
    if 'REAR' in u: return 'R'
    if 'TOP' in u or 'PLAN' in u: return 'T'
    return None
def work(n):
    G,T,D=pickle.load(open('/tmp/full/out/%s.pkl'%n,'rb'))
    C,L,A,direction=match2.match(G,T); parts=[]; used=[]
    for li,(x,y,t,h,joined) in enumerate(L):
        th=cl.TH.search(t); m=cl.PN.search(t); q=cl.QT.search(t)
        pn=m.group(1).strip() if m else None
        if pn: pn=re.sub(r'\s+\d(\.\d)?\s*[tT]\b.*$','',pn).strip(); pn=re.sub(r'\s+',' ',pn); pn=re.sub(r'\s*-\s*','-',pn).upper()
        a=A.get(li)
        if a:
            c=C[a[0]]; w,hh=c[2]-c[0],c[3]-c[1]
            parts.append(dict(pn=pn,t=float(th.group(1)),q=int(q.group(1) or q.group(2)) if q else None,L=round(max(w,hh),1),W=round(min(w,hh),1),nh=c[5],txt=t,bb=c[:4],gap=a[1],joined=joined)); used.append(c[:4])
        else: parts.append(dict(pn=pn,t=float(th.group(1)),q=None,L=None,W=None,nh=0,txt=t,bb=None,joined=joined))
    def inpart(px,py):
        for b in used:
            if b[0]-120<=px<=b[2]+120 and b[1]-120<=py<=b[3]+120: return True
        return False
    lin=[]
    for d in D:
        if not (d[6].startswith('DIMENSION_LINEAR') or d[6].startswith('DIMENSION_ALIGNED')): continue
        m=d[0]
        if m<250: continue
        if inpart(d[1],d[2]) or inpart(d[3],d[4]): continue
        dx,dy=abs(d[3]-d[1]),abs(d[4]-d[2])
        o='h' if abs(dx-m)<=max(1,0.02*m) else 'v' if abs(dy-m)<=max(1,0.02*m) else 'x'
        lin.append((round(m,1),o,min(d[1],d[3]),max(d[1],d[3]),min(d[2],d[4]),max(d[2],d[4])))
    adims=sorted(set(l[0] for l in lin))
    feats=collections.defaultdict(set); nv=collections.Counter()
    for x,y,t,h in T:
        k=vkind(t)
        if not k: continue
        nv[k]+=1
        H=sorted(set(l[0] for l in lin if l[1]=='h' and l[2]-80<=x<=l[3]+80 and y-400<=l[4]<=y+4500),reverse=True)
        wmax=H[0] if H else 1500
        V=sorted(set(l[0] for l in lin if l[1]=='v' and x-wmax/2-600<=l[2]<=x+wmax/2+600 and y-200<=(l[4]+l[5])/2<=y+4500),reverse=True)
        for i,v in enumerate(H[:3]): feats['%s가로%d'%(k,i+1)].add(v)
        for i,v in enumerate(V[:3]): feats['%s세로%d'%(k,i+1)].add(v)
    return n,dict(meta=old[n]['meta'],parts=parts,adims=adims,feats={k:sorted(v) for k,v in feats.items()},direction=direction,nviews=dict(nv))
if __name__=='__main__':
    with Pool(4) as p: R=dict(p.map(work,sorted(old),chunksize=4))
    pickle.dump(R,open('/tmp/full/res/docs2.pkl','wb'))
    print(collections.Counter(d['direction'] for d in R.values()))
    tot=sum(len(d['parts']) for d in R.values()); ok=sum(1 for d in R.values() for p in d['parts'] if p['L']); pn=sum(1 for d in R.values() for p in d['parts'] if p['L'] and p['pn']); j=sum(1 for d in R.values() for p in d['parts'] if p['joined'])
    print('labels',tot,'matched',ok,'with pn',pn,'joined',j)
    fc=collections.Counter(k for d in R.values() for k in d['feats']); print(fc.most_common(30))
    print(collections.Counter(tuple(sorted(d['nviews'].items())) for d in R.values()).most_common(8))
