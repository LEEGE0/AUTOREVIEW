# 검도 for parts without 품번: compare with same-thickness same-size parts in other drawings (identity = shape, not 품번)
import pickle,collections,numpy as np,sys
sys.path.insert(0,'/tmp/full'); import hp,review
D=pickle.load(open('res/docs3.pkl','rb')); G0=pickle.load(open('res/geo0.pkl','rb'))
DOOR={(r[0],r[1]) for r in pickle.load(open('res/dcls_all.pkl','rb')) if r[7]>=0.5}
IT=[]
for n,gs in G0.items():
    for pi,g in enumerate(gs):
        if not g or (n,pi) in DOOR: continue
        p=D[n]['parts'][pi]; IT.append((n,pi,p.get('t'),hp.canon(g)))
IDX=collections.defaultdict(list)
for i,(n,pi,t,g) in enumerate(IT): IDX[(t,round(g['w']),round(g['h']))].append(i)
def others(i):
    n,pi,t,g=IT[i]; out=[]
    for dw in (-1,0,1):
        for dh in (-1,0,1):
            for j in IDX.get((t,round(g['w'])+dw,round(g['h'])+dh),()):
                m,_,_,h=IT[j]
                if m!=n and hp.same(h,g): out.append((m,h))
    return out
def work(i):
    n,pi,t,g=IT[i]; o=others(i)
    # one instance per other drawing per pattern is enough; cap to keep it fast
    r=review.check(g,o[:200])
    return dict({k:v for k,v in r.items() if k!='pat'},doc=n,pi=pi,t=t,w=g['w'],h=g['h'],ndoc=len({m for m,_ in o}))
if __name__=='__main__':
    from multiprocessing import Pool
    with Pool(4) as p: R=p.map(work,range(len(IT)),chunksize=50)
    pickle.dump(R,open('res/nr1.pkl','wb'))
    c=collections.Counter((r['st'],r['lv']) for r in R); print(len(IT),'unnamed non-door parts',sorted(c.items(),key=lambda x:-x[1]))
