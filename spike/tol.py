import pickle,sys,collections,numpy as np
from scipy.spatial import cKDTree
sys.path.insert(0,'/tmp/full'); import gm,hp
from multiprocessing import Pool
occ=pickle.load(open('res/gocc.pkl','rb')); R=pickle.load(open('res/ch.pkl','rb')); res,fold=pickle.load(open('res/chnn2.pkl','rb'))
def tolhole(p,t,tol=1.0):
    """subset relation: smaller hole set fully inside larger; extras share a diameter with a matched hole. returns (ok, n_small, n_big)"""
    P=np.array(p['C'],float).reshape(-1,3); T=np.array(t['C'],float).reshape(-1,3)
    if len(P)==len(T) or not len(P) or not len(T): return False,len(P),len(T)
    S,B=(P,T) if len(P)<len(T) else (T,P)
    d,idx=cKDTree(B).query(S,p=np.inf)
    if not (d<=tol).all(): return False,len(S),len(B)
    m=set(idx.tolist()); md=set(round(B[i,2],1) for i in m)
    ex=[i for i in range(len(B)) if i not in m]
    return all(round(B[i,2],1) in md for i in ex),len(S),len(B)
def besttol(p,t):
    for fx in (0,1):
        for fy in (0,1):
            r=tolhole(gm.flip(p,fx,fy),t)
            if r[0]: return r
    return r
def inst(pn):
    d=collections.defaultdict(list)
    for n,g in occ[pn]: d[n].append(hp.canon(g))
    return d
def work(pn_rows):
    pn,rows=pn_rows; d=inst(pn); out=[]; seen=collections.Counter()
    for i,r,j in rows:
        n=r['doc']; gl=d[n]
        same=[g for g in gl if any(hp.same(t,g) for m,ts in d.items() if m!=n for t in ts)]
        k=seen[n]; seen[n]+=1
        if k>=len(same): out.append((i,None)); continue
        g=same[k]; c=r['c'][j]
        if c['hole']: out.append((i,'ok')); continue
        ts=[t for t in d[c['docs'][0]] if hp.same(t,g)]
        ts=[t for t in ts if len(t['C'])==c['nc']] or ts
        if not ts: out.append((i,None)); continue
        ok,a,b=besttol(ts[0],g); out.append((i,('count',a,b) if ok else 'diff'))
    return out
if __name__=='__main__':
    by=collections.defaultdict(list)
    for i,r in enumerate(R): by[r['pn']].append((i,r,res[i][0]))
    with Pool(4) as p: O=[o for x in p.imap_unordered(work,list(by.items()),chunksize=8) for o in x]
    T=dict(O); pickle.dump(T,open('res/tol.pkl','wb'))
    c=collections.Counter('count' if isinstance(v,tuple) else v for v in T.values()); print(c)
    dd=collections.Counter((v[1],v[2]) for v in T.values() if isinstance(v,tuple)); print(dd.most_common(15))
    dl=collections.Counter(v[2]-v[1] for v in T.values() if isinstance(v,tuple)); print(sorted(dl.items())[:12])
