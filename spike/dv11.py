# final door verdicts, both directions. shift = same hole pattern drawn elsewhere on the same leaf (<=150 mm) and not explained by any door hole
import pickle,collections,csv,sys,numpy as np
from scipy.spatial import cKDTree
import dv1,dv2,dr1b
D=dv1.D; BAD=('자리에 아무것도 없음','어긋남'); USER=dr1b.USER+[{('C',3.2),('C',6.0),('E',82)}]
def same(a,b): return a[0]==b[0]=='E' or (a[0]==b[0] and abs(a[1]-b[1])<=.2)
def twin(Q,kq,xy,kl,free,tr,R=150):
    """best shift moving pattern Q onto unexplained view features; needs >=3 features and >=80% of them"""
    if len(Q)<3 or not free.any(): return None
    best=None; seen=set(); step=[0,len(Q)//2]
    for i in step:
        for j in tr.query_ball_point(Q[i],R):
            if not free[j] or not same(kq[i],kl[j]): continue
            t=xy[j]-Q[i]; r=float(np.hypot(*t)); key=(round(t[0]),round(t[1]))
            if r<3 or key in seen: continue
            seen.add(key); d,jj=tr.query(Q+t); ok=np.array([dd<=1.5 and free[q] and same(k,kl[q]) for dd,q,k in zip(d,jj,kq)]); f=ok.mean()
            if f>=.8 and (best is None or (round(f,2),-r)>(round(best[0],2),-best[1])): best=(f,r,t,set(jj[ok]))
    return best
def work(n,X,ALL):
    T,L,C,A=dv2.load(n); bbs=[p['bb'] for p in D[n]['parts'] if p.get('bb')]; out=[]
    G_=lambda x:dv1.tr(x['xy'],*x['pl'][:2])+list(x['pl'][2:])
    for x,r in X:
        P=x['P']; box=P['box']; xy,kl=dr1b.view_feats(box,L,C,bbs); G=G_(x); vs={}
        x['leaf4']=P['ne']==4; x['clutter']=float(np.mean([o['sh'][200] for o in x['ob']]))
        # features of the other doors drawn on the same place (outer/inner leaf of a double door)
        oth=[G_(z) for z in ALL if z['pi']!=x['pi'] and z['vi']==x['vi'] and min(z['box'][2],box[2])-max(z['box'][0],box[0])>.6*(box[2]-box[0]) and min(z['box'][3],box[3])-max(z['box'][1],box[1])>.6*(box[3]-box[1])]
        ot=cKDTree(np.vstack(oth)) if oth else None
        if len(xy):
            tr=cKDTree(xy); d,j=cKDTree(G).query(xy); free=np.array([not(dd<=1.5 and same(k,x['kl'][q])) for dd,q,k in zip(d,j,kl)])
        for oi,o in enumerate(x['ob']):
            fv=o['fv']; o['sh2']=None; ks={k for k,c in o['sig']}
            if o['fr']<.7 and len(xy):
                # view features near the pattern itself count as free only when nothing of this door fits them
                t=twin(G[o['idx']],[x['kl'][i] for i in o['idx']],xy,kl,free,tr)
                if t: o['sh2']=(t[2],t[3])
            hd=any(k[0]=='C' and 29<=k[1]<=32 for k in ks) and any(k[0]=='C' and 5<=k[1]<=5.6 for k in ks)  # handle
            hs=float(np.hypot(*o['sh2'][0])) if hd and o['sh2'] is not None else 0
            nm=o['kind'] in('명판홀','소형홀') or ks in USER or (ks<={('C',3.2),('C',6.0),('E',82)})
            if nm: o['fin']='일치' if fv=='일치' else '도면마다 다름(사용자 판정)'
            elif fv=='일치': o['fin']='일치'
            elif hd and hs<10: o['fin']='손잡이(사용자 판정)'
            elif len(o['idx'])<=4 and all(k[0]=='E' and k[1]<=30 for k in ks): o['fin']='중심 표시'
            elif o['sh2'] is not None: o['fin']='다름'
            elif fv in BAD: o['fin']='기호로 그려짐' if o['cov']>=.5 else '다름'
            else: o['fin']=fv
            if o['fin']=='다름' and (not x['leaf4'] or x['clutter']>=.6): o['fin']='문짝 자리 불확실'
        rv=[]
        if r is not None:
            for o in r[5]:
                if o['v']!='전개도에 빠짐': continue
                q=r[3][o['idx']]; v='다름'
                if ot is not None and (ot.query(q)[0]<=1.5).mean()>=.7: v='다른 도어(이중문) 것'
                elif all(k[0]=='E' for k,c in o['sig']) and any(abs(z['h']-x['h'])>100 and {k for k,c in o['sig']}<=set(z['kl']) for z in ALL): v='다른 도어(이중문) 것'  # opening outline of the outer door seen on the inner one
                elif not x['leaf4'] or x['clutter']>=.6: v='문짝 자리 불확실'
                rv.append((v,o['bb'],o['sig'],len(o['idx'])))
        x['rv']=rv; out.append(x)
    return out
if __name__=='__main__':
    P=collections.defaultdict(list); PK={}
    for n,ys in pickle.load(open('res/dv4d.pkl','rb')):
        for y in ys: P[n].append(y); PK[(n,y['pi'])]=y
    R={(r[0],r[1]):r for r in pickle.load(open('res/dr1b.pkl','rb'))}; by=collections.defaultdict(list)
    for x in pickle.load(open('res/dv8b.pkl','rb')):
        if x['true']: x['P']=PK[(x['doc'],x['pi'])]; by[x['doc']].append((x,R.get((x['doc'],x['pi']))))
    from multiprocessing import Pool
    with Pool(4) as p: Z=[x for o in p.starmap(work,[(n,X,P[n]) for n,X in by.items()],chunksize=2) for x in o]
    pickle.dump(Z,open('res/dv11.pkl','wb'))
    print('verified',len(Z),'4 edges',sum(x['leaf4'] for x in Z),'cluttered',sum(x['clutter']>=.6 for x in Z))
    print('forward',collections.Counter(o['fin'] for x in Z for o in x['ob']).most_common()); print('reverse',collections.Counter(v[0] for x in Z for v in x['rv']))
    F=[x for x in Z if any(o['fin']=='다름' for o in x['ob']) or any(v[0]=='다름' for v in x['rv'])]; print('flag doors',len(F),'drawings',len({x['doc'] for x in F}))
    for x in F: print(D[x['doc']]['meta']['name'][:16],x['pi'],x['pn'],[(o['sig'][:3],None if o['sh2'] is None else np.round(o['sh2'][0]).tolist()) for o in x['ob'] if o['fin']=='다름'],[v[2] for v in x['rv'] if v[0]=='다름'])
