# catch rate: move or delete one correct hole group of a verified door and see whether the final check flags it
import pickle,collections,numpy as np
from scipy.spatial import cKDTree
import dv1,dv2,dr1b
from dv11 import twin,same,D,USER
def work(n,X):
    T,L,C,A=dv2.load(n); bbs=[p['bb'] for p in D[n]['parts'] if p.get('bb')]; rs=np.random.RandomState(1); out=[]
    for x in X:
        xy,kl=dr1b.view_feats(x['P']['box'],L,C,bbs)
        if not len(xy): continue
        tr=cKDTree(xy); G=dv1.tr(x['xy'],*x['pl'][:2])+list(x['pl'][2:])
        for o in x['ob']:
            if o['fr']<.7: continue
            ks={k for k,c in o['sig']}; nm=o['kind'] in('명판홀','소형홀') or ks in USER
            keep=np.ones(len(G),bool); keep[o['idx']]=False
            if not keep.any(): continue
            d,j=cKDTree(G[keep]).query(xy); kk=[k for k,q in zip(x['kl'],keep) if q]; free=np.array([not(a<=1.5 and same(k,kk[b])) for a,b,k in zip(d,j,kl)])
            for s in (5,10,50,100):
                a=rs.rand()*2*np.pi; Q=G[o['idx']]+[s*np.cos(a),s*np.sin(a)]; out.append((dr1b.grp(n),s,bool(not nm and x['leaf4'] and x['clutter']<.6 and twin(Q,[x['kl'][i] for i in o['idx']],xy,kl,free,tr) is not None or (s>=50 and not nm and x['leaf4'] and x['clutter']<.6 and o['sh'][s]<.5 and not(o['kn']>=10 and o['kz']>=.5))),nm))
    return out
if __name__=='__main__':
    by=collections.defaultdict(list); Z=pickle.load(open('res/dv11.pkl','rb'))
    for x in Z: by[x['doc']].append(x)
    from multiprocessing import Pool
    with Pool(4) as p: O=[o for r in p.starmap(work,list(by.items()),chunksize=2) for o in r]
    for s in (5,10,50,100):
        q=[o for o in O if o[1]==s]; print('move',s,'caught %.1f%% of %d groups'%(100*np.mean([o[2] for o in q]),len(q)),'| without nameplate kinds %.1f%% of %d'%(100*np.mean([o[2] for o in q if not o[3]]),sum(not o[3] for o in q)),{g:round(100*np.mean([o[2] for o in q if o[0]==g and not o[3]])) for g in('PKO','옥외','PKI/옥내')})
    ok={(x['doc'],x['pi']) for x in Z if x['leaf4'] and x['clutter']<.6}
    E=[(dr1b.grp(r[0]),(r[0],r[1]) in ok and o['kn']>=10 and (o['ke'] or 0)>=.9 and {k for k,c in o['sig']} not in USER) for r in pickle.load(open('res/dr1b.pkl','rb')) for o in r[5] if o['v']=='일치']
    print('missing hole caught %.1f%% of %d'%(100*np.mean([e[1] for e in E]),len(E)),{g:round(100*np.mean([e[1] for e in E if e[0]==g])) for g in('PKO','옥외','PKI/옥내')})
