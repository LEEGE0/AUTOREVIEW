# hole / outline check by shape identity
import pickle,collections,copy,random,sys,numpy as np
import id1,review
from id1 import IT,KEY,SC,TYPE,PN,D
from functools import lru_cache
REP={}
for k,key in enumerate(KEY): REP.setdefault((SC[k],key),k)
def check(k,g=None,key=None):
    n,i,t,g0=IT[k]; own=g is None; g=g or g0; key=key or KEY[k]
    P=collections.defaultdict(set); R={}
    for j in id1.near(t,g):
        if IT[j][0]!=n and TYPE[j] is None: P[KEY[j]].add(IT[j][0]); R.setdefault(KEY[j],j)
    dd=set().union(*P.values()) if P else set(); nd=len(dd); r=dict(k=k,nd=nd,np=len(P),lv=0,ot=[],op=[],near=None)
    if nd<3: return dict(r,st='근거부족',why='같은 크기 부품이 있는 다른 도면 %d장뿐'%nd)
    if key in P and abs(IT[R[key]][3]['w']-g['w'])<=.5:
        a,b,ot,op,lf=review.diff(IT[R[key]][3],g)
        if a+b==0 and lf>=.999: return dict(r,st='정상',why='')
    best=None; top=max(map(len,P.values()))/nd
    for q,j in R.items():
        a,b,ot,op,lf=review.diff(IT[j][3],g); z=(a+b,-lf,ot,op,j,q)
        if best is None or z[:2]<best[:2]: best=z
    df,lf,ot,op,j,q=best; lf=-lf; r.update(ot=ot,op=op,near=j,lf=lf)
    if df==0 and lf>=.999: return dict(r,st='정상',why='')
    if df and review.countonly(ot,op,g): return dict(r,st='정상',why='4·6·8타 차이')
    tot=len(g['C'])+len(IT[j][3]['C'])
    if lf<.5 or (df>2 and df>.5*tot): return dict(r,st='근거부족',why='크기만 같은 다른 부품')
    if df==0:
        lv=2 if nd>=5 and len(P)==1 else 1 if lf<.9 else 0
        return dict(r,st='외형' if lv else '정상',lv=lv,why='타공은 같고 외형선이 다름 (같은 크기 부품이 있는 다른 도면 %d장)'%nd)
    X=list(ot)+list(op); mk=sum(round(float(x[2]),1) in (1.5,2.0) for x in X)
    if mk==len(X) and SC[k] in id1.K12: return dict(r,st='정상',why='절곡 마킹 삭제(사용자 판정)')
    return dict(r,st='타공',lv=2 if nd>=5 and top>=.8 else 1,mk=mk,why='같은 크기 부품이 있는 다른 도면 %d장과 타공 %d개가 다름%s'%(nd,len(X),' (절곡 마킹 %d개 포함)'%mk if mk else ''))
def inj(a):
    k,kind=a; g=copy.deepcopy(IT[k][3]); rs=random.Random(k); C=[i for i,c in enumerate(g['C']) if round(c[2],1) not in (.5,1.5,2.)]
    if not C: return None
    i=rs.choice(C); c=g['C'][i]
    if kind=='miss': g['C'].pop(i)
    else: g['C'][i]={'move10':(c[0]+10,c[1],c[2]),'move2':(c[0]+2,c[1],c[2]),'dia':(c[0],c[1],round(c[2]+1,1))}[kind]
    return check(k,g,(tuple(sorted((round(x),round(y),d) for x,y,d in g['C'])),len(g['L'])))['lv']
if __name__=='__main__':
    from multiprocessing import Pool
    J=[k for k in range(len(IT)) if TYPE[k] is None]; print('parts',len(IT),'types',collections.Counter(TYPE))
    with Pool(4) as p:
        R=p.map(check,J,chunksize=40)
        g=collections.defaultdict(list)          # one design change over >=3 sizes of the same strip width = 일괄변경
        for r in R:
            if r['lv']: n,i,t,q=IT[r['k']]; g[(n,t,round(q['h']),r['st'],len(r['ot'])+len(r['op']),r.get('mk'))].append(r)
        for v in g.values():
            if len({SC[r['k']] for r in v})>=3:
                for r in v: r['lv']=0; r['st']='일괄변경'
        pickle.dump(R,open('res/id2.pkl','wb')); print(collections.Counter((r['st'],r['lv']) for r in R).most_common())
        c=collections.Counter(bool(PN[r['k']]) for r in R if r['lv']); print('flags named/unnamed',c)
        S=[r['k'] for r in R if r['st']=='정상' and r['nd']>=3]; S=random.Random(0).sample(S,1500)
        for kd in ('move10','move2','miss','dia'):
            L=np.array([x for x in p.map(inj,[(k,kd) for k in S],chunksize=20) if x is not None]); print(kd,len(L),'flagged %.1f%% strong %.1f%%'%(100*(L>0).mean(),100*(L==2).mean()))
