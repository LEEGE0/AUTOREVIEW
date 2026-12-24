# apply user verdicts (2026-12-22) on 확인 5 to the door vs 도어타공도 check
import pickle,collections,numpy as np,csv,os,sys
import dv1,dv2,dv7
D=dv1.D; conf=pickle.load(open('res/dv6b.pkl','rb')); NP=pickle.load(open('res/name_pos.pkl','rb'))
BAD=('자리에 아무것도 없음','어긋남')
for x in conf: x['true']=bool(np.mean([o['fr']>=.7 for o in x['ob']])>=.6)
def kind(sig):
    ks=[k for k,c in sig]
    if all(k[0]=='C' and 3.0<=k[1]<=3.6 for k in ks): return '명판홀' if sum(c for k,c in sig)>=2 else '소형홀'
    if sig==((('E',26),2),): return '명판홀'
    # handle as confirmed by user (3-1, 4-2): d5.2 x4 + d30 + 40mm lines. 
    if dict(sig).get(('C',30.0))==1 and dict(sig).get(('C',5.2))==4: return '손잡이'
    # same handle, larger size: 8-1 was judged wrong only because the door had been overlaid on the wrong leaf (fixed 2026-12-24)
    if dict(sig).get(('C',31.0))==1 and dict(sig).get(('C',5.5))==4: return '손잡이'
    if all(k[0]=='C' and 95<=k[1]<=110 for k in ks): return '팬'
    return None
def shape(x,o):
    P=x['xy'][o['idx']]; w,h=np.ptp(P[:,0]),np.ptp(P[:,1]); return (o['sig'],round(max(w,h)),round(min(w,h)))
pos={(r['doc'],r['pi'],r['oi']):r for r in NP}
# where nameplate groups usually sit (share per 0.1 band of door height), leave own drawing out
band=lambda v:min(9,int(v*10))
GV=[(r['doc'],r['v']) for r in NP if sum(c for k,c in r['sig'])>=2]
# 1) kinds; nameplate shapes = same sig and same size as a nameplate-kind object anywhere (user: same hole size / same proportions -> 명판홀)
NS=set()
for x in conf:
    for o in x['ob']:
        o['kind']=kind(o['sig'])
        if o['kind']=='명판홀': NS.add(shape(x,o))
for x in conf:
    G=x['xy']; fans=[G[o['idx']].mean(0) for o in x['ob'] if o['kind']=='팬']
    for o in x['ob']:
        if o['kind'] is None and shape(x,o) in NS: o['kind']='명판홀'
        # fan mounting holes: only d6 circles within 120 mm of a fan cutout centre
        if o['kind'] is None and fans and all(k==('C',6.0) for k,c in o['sig']) and min(np.abs(G[o['idx']][:,None]-np.array(fans)[None]).max(-1).min() for _ in [0])<=120: o['kind']='팬'
for x in conf:
    for oi,o in enumerate(x['ob']):
        k=o['kind']; o['fv']=o['v']
        if k in('명판홀','소형홀','손잡이','팬') and o['v'] in BAD: o['fv']='원래 안 그리는 종류(사용자 판정)'
        if False and k=='명판홀' and x['true']:  # user 2026-12-23: nameplate position differs per door, no question
            r=pos[(x['doc'],x['pi'],oi)]; oth=[v for d,v in GV if d!=x['doc']]
            sh=float(np.mean([v<=r['v']+0.05 for v in oth])); o['vpos']=r['v']; o['vshare']=sh
            if sh<0.05: o['fv']='질문(명판홀 위치)'
pickle.dump(conf,open('res/dv8b.pkl','wb'))
V=[x for x in conf if x['true']]; O=[o for x in V for o in x['ob']]
c=collections.Counter(o['fv'] for o in O); print(c)
FL=lambda o:o['fv'] in BAD; Q=lambda o:o['fv'].startswith('질문')
fd=[x for x in V if any(FL(o) for o in x['ob'])]; qd=[x for x in V if any(Q(o) for o in x['ob'])]
print('flag objs',sum(map(FL,O)),'doors',len(fd),'drawings',len({x['doc'] for x in fd}),'| question objs',sum(map(Q,O)),'doors',len(qd),'drawings',len({x['doc'] for x in qd}))
for k,v in collections.Counter(o['sig'] for o in O if FL(o)).most_common(12): print(v,k)
