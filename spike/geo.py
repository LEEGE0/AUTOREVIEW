import pickle,collections,math,sys
from multiprocessing import Pool
D3=pickle.load(open('/tmp/full/res/docs3.pkl','rb'))
def pb(p):
    k=p[0]
    if k=='L': return min(p[1],p[3]),min(p[2],p[4]),max(p[1],p[3]),max(p[2],p[4])
    r=p[3]; return p[1]-r,p[2]-r,p[1]+r,p[2]+r   # arcs: loose bbox by full circle; refine below
def work(n):
    P=pickle.load(open('/tmp/full/prim/%s.pkl'%n,'rb')); cell=400; grid=collections.defaultdict(list)
    for i,p in enumerate(P):
        if p[0]=='A':
            x=p[1]+p[3]*math.cos(p[4]); y=p[2]+p[3]*math.sin(p[4])
        else: x,y=p[1],p[2]
        grid[(int(x//cell),int(y//cell))].append(i)
    out=[]
    for part in D3[n]['parts']:
        if not part.get('pn') or not part.get('bb'): out.append(None); continue
        x0,y0,x1,y1=part['bb']; w,h=x1-x0,y1-y0; rot=h>w+1e-6
        def T(x,y):
            x-=x0; y-=y0
            return (round(y,2),round(w-x,2)) if rot else (round(x,2),round(y,2))
        C=[];Ls=[];As=[]
        for cx in range(int((x0-1)//cell),int((x1+1)//cell)+1):
            for cy in range(int((y0-1)//cell),int((y1+1)//cell)+1):
                for i in grid.get((cx,cy),()):
                    p=P[i]
                    if p[0]=='L':
                        if min(p[1],p[3])<x0-1 or max(p[1],p[3])>x1+1 or min(p[2],p[4])<y0-1 or max(p[2],p[4])>y1+1: continue
                        a=T(p[1],p[2]); b=T(p[3],p[4])
                        if a>b: a,b=b,a
                        if a!=b: Ls.append(a+b)
                    elif p[0]=='C':
                        if p[1]<x0-1 or p[1]>x1+1 or p[2]<y0-1 or p[2]>y1+1: continue
                        C.append(T(p[1],p[2])+(round(2*p[3],2),))
                    else:
                        xs=p[1]+p[3]*math.cos(p[4]); ys=p[2]+p[3]*math.sin(p[4]); xe=p[1]+p[3]*math.cos(p[5]); ye=p[2]+p[3]*math.sin(p[5])
                        if min(xs,xe)<x0-1 or max(xs,xe)>x1+1 or min(ys,ye)<y0-1 or max(ys,ye)>y1+1: continue
                        c=T(p[1],p[2]); d=math.pi/2 if rot else 0
                        As.append(c+(round(p[3],2),round((p[4]-d)%(2*math.pi),3),round((p[5]-d)%(2*math.pi),3)))
        out.append(dict(C=sorted(set(C)),L=sorted(set(Ls)),A=sorted(set(As)),w=round(max(w,h),2),h=round(min(w,h),2)))
    return n,out
if __name__=='__main__':
    with Pool(4) as p: R=dict(p.map(work,sorted(D3),chunksize=2))
    pickle.dump(R,open('/tmp/full/res/geo.pkl','wb'))
    G=[g for v in R.values() for g in v if g]
    import statistics as st
    print(len(G),'median circles',st.median(len(g['C']) for g in G),'lines',st.median(len(g['L']) for g in G),'arcs',st.median(len(g['A']) for g in G),'no circles',sum(1 for g in G if not g['C']))
