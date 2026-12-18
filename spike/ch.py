import pickle,sys,collections,random
import numpy as np
sys.path.insert(0,'/tmp/full'); import gm,hp
from multiprocessing import Pool
D=pickle.load(open('/tmp/full/res/docs3.pkl','rb'))
def sig(g): return (tuple(sorted((round(x),round(y),d) for x,y,d in g['C'])),len(g['L']),len(g['A']))
def work(item):
    pn,v=item; out=[]
    v=[(n,hp.canon(g)) for n,g in v]
    for n,g in v:
        ss=[(m,t) for m,t in v if m!=n and hp.same(t,g)]
        if not ss: continue
        pats=collections.defaultdict(list)
        for m,t in ss: pats[sig(t)].append((m,t))
        me=D[n]['meta']; C=[]
        for s,L in pats.items():
            r=gm.compare(L[0][1],g,1.0)
            ms=[D[m]['meta'] for m,_ in L]
            dd=[abs(int(x['date'])-int(me['date'])) for x in ms]  # same year MMDD
            C.append(dict(share=len(L)/len(ss),n=len(L),ntot=len(ss),mind=min(dd),cust=max(x['cust']==me['cust'] for x in ms),custshare=np.mean([x['cust']==me['cust'] for x in ms]),typ=np.mean([x['typ']==me['typ'] for x in ms]),faces=np.mean([x['faces']==me['faces'] for x in ms]),
                          later=np.mean([int(x['date'])>int(me['date']) for x in ms]),hole=r[0],both=r[0] and r[1],hf=r[2],lf=r[3],nc=len(L[0][1]['C']),nl=len(L[0][1]['L']),docs=[m for m,_ in L]))
        out.append(dict(pn=pn,doc=n,c=C))
    return out
if __name__=='__main__':
    occ=pickle.load(open('/tmp/full/res/gocc.pkl','rb')); items=sorted(occ.items(),key=lambda x:-len(x[1]))
    with Pool(4) as p: R=[r for o in p.imap_unordered(work,items,chunksize=4) for r in o]
    pickle.dump(R,open('/tmp/full/res/ch.pkl','wb'))
    N=len(R); f=lambda key,k='both':round(100*np.mean([max(r['c'],key=key)[k] for r in R]),1)
    print(N,'npat mean',np.mean([len(r['c']) for r in R]),'single pattern',np.mean([len(r['c'])==1 for r in R]))
    for k in ('hole','both'):
        print(k,'oracle',round(100*np.mean([max(c[k] for c in r['c']) for r in R]),1),'share',f(lambda c:c['share'],k),'recent',f(lambda c:-c['mind'],k),'cust',f(lambda c:(c['cust'],c['share']),k),'cust+typ',f(lambda c:(c['cust'],c['typ'],c['share']),k))
    # near-miss distribution for most-common
    lf=[max(r['c'],key=lambda c:c['share'])['lf'] for r in R]; hf=[max(r['c'],key=lambda c:c['share'])['hf'] for r in R]
    print('lf quantiles',np.quantile(lf,[.1,.2,.25,.3,.5]),'hf',np.quantile(hf,[.05,.1,.15,.2,.5]))
