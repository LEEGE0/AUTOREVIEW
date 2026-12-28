# quantity flags -> final list; missing-part check; catch rates. Uses qt1 relations.
import pickle,collections,numpy as np
import qt1
D=qt1.D; docs=qt1.docs; IDS=qt1.IDS; Q=qt1.Q; P=Q>0; ix=qt1.ix
def variants(n,k):
    """EA per distinct size of the same id in this drawing; labels without linked geometry join the variant of their thickness"""
    c=collections.Counter(); un=[]
    for i,q in qt1.RAW[n][k]:
        p=D[n]['parts'][i]
        if p.get('L'): c[(p['t'],round(p['L']),round(p['W']))]+=q or 0
        else: un.append((p['t'],q or 0))
    for t,q in un:
        m=[v for v in c if v[0]==t]; c[m[0] if m else (t,None,None)]+=q
    return c
def verdict(o):
    """None = not judged, 정상, or 강/약"""
    if o['pred'] is None or o['share']<.9: return None
    if o['pred']==o['q']: return '정상'
    v=variants(o['doc'],o['k'])
    if len(v)>1 and any(q==o['pred'] for q in v.values()): return '정상'   # an extra size of the same 품번 is a different job-specific part
    if len(v)>1: return None
    if o['k'][0]=='U' and o['q']<o['pred'] and any(t==o['k'][1] and (q or 1)<=o['pred']-o['q'] for t,q in qt1.LOOSE[o['doc']]): return None  # a label whose outline was not linked may be the rest
    return '강' if o['share']>=.95 and o['n']>=20 else '약'
def missing(A,hide=None):
    """named parts absent from drawing A (row). hide = pretend this column is absent too"""
    row=P[A].copy()
    if hide is not None: row[hide]=False
    B=np.where(row[:-2])[0]; oth=np.ones(len(docs),bool); oth[A]=False; Pn=P[oth].astype(np.float32)
    n=Pn[:,B].sum(0); B=B[n>=15]; n=n[n>=15]
    if len(B)<5: return {}
    C=Pn[:,B].T@Pn[:,:-2]/n[:,None]; s=(C>=.97).sum(0); f=s/len(B); out={}
    for j in ([hide] if hide is not None else np.where(~P[A][:-2])[0]):
        if IDS[j][0]=='P' and IDS[j] not in qt1.SKIP and s[j]>=5: out[j]=(int(s[j]),float(f[j]))
    return out
if __name__=='__main__':
    OUT,_=pickle.load(open('res/qt1.pkl','rb')); c=collections.Counter()
    for o in OUT: o['v']=verdict(o); c[o['v']]+=1
    F=[o for o in OUT if o['v'] in('강','약')]; print(c,'drawings',len({o['doc'] for o in F}),'강 drawings',len({o['doc'] for o in F if o['v']=='강'}))
    allit=sum(1 for n in docs for k,v in qt1.RAW[n].items() if not any(qt1.isdoor(n,i,D[n]['parts'][i]) or (k[0]=='U' and qt1.plate(D[n]['parts'][i])) for i,q in v))
    print('all items to check',allit,'judged share %.1f%%'%(100*(c['정상']+c['강']+c['약'])/allit))
    ty=collections.defaultdict(lambda:[0,0]); 
    for n in docs:
        for k,v in qt1.RAW[n].items():
            if not any(qt1.isdoor(n,i,D[n]['parts'][i]) or (k[0]=='U' and qt1.plate(D[n]['parts'][i])) for i,q in v): ty[D[n]['meta']['typ']][1]+=1
    for o in OUT: ty[D[o['doc']]['meta']['typ']][0]+=o['v'] is not None
    print({t:'%.0f%%'%(100*a/b) for t,(a,b) in ty.items()})
    pickle.dump(OUT,open('res/qt2.pkl','wb'))
    M=[(a,j,v) for a in range(len(docs)) for j,v in missing(a).items()]; print('missing',len(M),'drawings',len({m[0] for m in M}))
    rs=np.random.RandomState(0); T=[(a,j) for a in range(len(docs)) for j in np.where(P[a][:-2])[0] if IDS[j][0]=='P' and IDS[j] not in qt1.SKIP]; T=[T[i] for i in rs.choice(len(T),600,replace=False)]
    H=[missing(a,j).get(j) for a,j in T]
    for th in (0,.2,.35,.5): print('frac>=',th,'caught %.1f%%'%(100*np.mean([h is not None and h[1]>=th for h in H])),'flags',sum(v[1]>=th for _,_,v in M),'drawings',len({a for a,_,v in M if v[1]>=th}))
    for a,j,v in sorted(M,key=lambda z:-z[2][1])[:40]: print(D[docs[a]]['meta']['name'][:26],IDS[j][1],v,'similar',[k[1] for k in qt1.RAW[docs[a]] if k[0]=='P' and k[1][:6]==IDS[j][1][:6]][:6])
    pickle.dump(M,open('res/qt2m.pkl','wb'))
