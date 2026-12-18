import pickle,re,collections,sys,hashlib
sys.path.insert(0,'/tmp/spike'); sys.path.insert(0,'/tmp/full'); import cl,match2
from multiprocessing import Pool
D2=pickle.load(open('/tmp/full/res/docs2.pkl','rb'))
def work(n):
    G,T,D=pickle.load(open('/tmp/full/out/%s.pkl'%n,'rb'))
    C,L,A,direction=match2.match(G,T)
    # index entities by grid
    cell=300; grid=collections.defaultdict(list)
    for i,g in enumerate(G):
        if max(g[2]-g[0],g[3]-g[1])>3300: continue
        grid[(int(g[0]//cell),int(g[1]//cell))].append(i)
    sig={}
    for li,(ci,gap) in A.items():
        c=C[ci]; x0,y0,x1,y1=c[:4]; holes=[]; nline=0; llen=0.0; narc=0; nins=0
        for cx in range(int((x0-1)//cell),int((x1+1)//cell)+1):
            for cy in range(int((y0-1)//cell),int((y1+1)//cell)+1):
                for i in grid.get((cx,cy),()):
                    g=G[i]
                    if g[0]<x0-0.5 or g[1]<y0-0.5 or g[2]>x1+0.5 or g[3]>y1+0.5: continue
                    t=g[4]
                    if t=='CIRCLE': holes.append((round((g[0]+g[2])/2-x0),round((g[1]+g[3])/2-y0),round(g[2]-g[0],1)))
                    elif t=='LINE':
                        nline+=1; w,h=g[2]-g[0],g[3]-g[1]; llen+=(w*w+h*h)**0.5
                    elif t=='ARC': narc+=1
                    elif t=='INSERT': nins+=1
                    elif t=='LWPOLYLINE': nline+=1; llen+=2*((g[2]-g[0])+(g[3]-g[1]))
        holes=sorted(set(holes))
        sig[li]=dict(holes=holes,nline=nline,llen=round(llen),narc=narc,nins=nins)
    out=[]
    li=-1
    # parts in docs2 follow label order L
    for li,p in enumerate(D2[n]['parts']):
        q=dict(p); s=sig.get(li)
        if s: q.update(s)
        out.append(q)
    return n,out
if __name__=='__main__':
    with Pool(4) as p: R=dict(p.map(work,sorted(D2),chunksize=4))
    for n in D2: D2[n]['parts']=R[n]
    pickle.dump(D2,open('/tmp/full/res/docs3.pkl','wb'))
    P=[p for d in D2.values() for p in d['parts'] if p.get('L')]
    print(len(P),'with holes',sum(1 for p in P if p.get('holes')),'median holes',sorted(len(p.get('holes',[])) for p in P)[len(P)//2],'with inserts',sum(1 for p in P if p.get('nins')))
