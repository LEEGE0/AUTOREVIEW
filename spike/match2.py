import pickle,re,collections,os,math,sys
sys.path.insert(0,'/tmp/spike'); import cl
PNONLY=cl.PN
def toplevel(C):
    C=sorted(C,key=lambda c:-(c[2]-c[0])*(c[3]-c[1])); out=[]
    import bisect
    for c in C:
        inside=False
        for o in out:
            if o[0]-1<=c[0] and o[1]-1<=c[1] and c[2]<=o[2]+1 and c[3]<=o[3]+1: inside=True; o[4]+=c[4]; o[5]+=c[5]; break
        if not inside: out.append(list(c))
    return out
def cands(labels,C,direction,maxd):
    # returns list of (dist,li,ci)
    R=[]
    for li,(x,y) in enumerate(labels):
        for ci,c in enumerate(C):
            if direction=='R':   # label right of part
                if not (c[1]-60<=y<=c[3]+60): continue
                g=x-c[2]
            elif direction=='L':
                if not (c[1]-60<=y<=c[3]+60): continue
                g=c[0]-x
            elif direction=='B':  # label below part
                if not (c[0]-60<=x<=c[2]+60): continue
                g=c[1]-y
            else:
                if not (c[0]-60<=x<=c[2]+60): continue
                g=y-c[3]
            if -150<=g<=maxd: R.append((max(g,0),li,ci))
    return R
def assign(R,nl):
    R.sort(); ul=set(); uc=set(); A={}
    for g,li,ci in R:
        if li in ul or ci in uc: continue
        ul.add(li); uc.add(ci); A[li]=(ci,g)
    return A
def match(G,T):
    C=[c for c in toplevel(cl.clusters(G)) if max(c[2]-c[0],c[3]-c[1])<=3300 and max(c[2]-c[0],c[3]-c[1])>=25]
    # join split labels: PN text left of thickness text on same row
    pnt=[(x,y,t,h) for x,y,t,h in T if PNONLY.search(t) and not cl.TH.search(t)]
    L=[]
    for x,y,t,h in T:
        th=cl.TH.search(t)
        if not th: continue
        m=PNONLY.search(t); joined=False
        if not m:
            best=None
            for px,py,pt,ph in pnt:
                if abs(py-y)<=max(h,ph,30)*0.8 and 0<x-px<=900:
                    if best is None or x-px<best[0]: best=(x-px,pt,px)
            if best: t=best[1].strip()+' '+t; joined=True; x=best[2]
        L.append((x,y,t,h,joined))
    pts=[(l[0],l[1]) for l in L]
    bestA=None;bestd=None
    for d in 'RLBA':
        A=assign(cands(pts,C,d,2500),len(pts))
        score=sum(1 for li,(ci,g) in A.items() if g<=1200)
        if bestA is None or score>len([1 for v in bestA.values() if v[1]<=1200]): bestA=A;bestd=d
    return C,L,bestA,bestd
if __name__=='__main__':
    n='4e9982219327'; G,T,D=pickle.load(open('/tmp/full/out/%s.pkl'%n,'rb')); C,L,A,d=match(G,T); print(len(L),len(A),d,sum(1 for l in L if l[4]))
