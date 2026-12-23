# apply user verdicts (2026-12-22) on 확인 5 to the door vs 도어타공도 check
import pickle,collections,numpy as np,csv,os,sys
import dv1,dv2,dv7
D=dv1.D; conf=pickle.load(open('res/dv6t.pkl','rb')); NP=pickle.load(open('res/name_pos.pkl','rb'))
BAD=('자리에 아무것도 없음','어긋남')
def kind(sig):
    ks=[k for k,c in sig]
    if all(k[0]=='C' and 3.0<=k[1]<=3.6 for k in ks): return '명판홀' if sum(c for k,c in sig)>=2 else '소형홀'
    cs=[k[1] for k in ks if k[0]=='C']
    if any(29<=d<=32 for d in cs) and any(5.0<=d<=5.6 for d in cs) and all((k[0]=='C' and (29<=k[1]<=32 or 5.0<=k[1]<=5.6)) or (k[0]=='E' and 38<=k[1]<=42) for k in ks): return '손잡이'
    return None
pos={(r['doc'],r['pi'],r['oi']):r for r in NP}
# where nameplate groups usually sit (share per 0.1 band of door height), leave own drawing out
band=lambda v:min(9,int(v*10))
GV=[(r['doc'],r['v']) for r in NP if sum(c for k,c in r['sig'])>=2]
for x in conf:
    for oi,o in enumerate(x['ob']):
        k=kind(o['sig']); o['kind']=k; o['fv']=o['v']
        if k in('명판홀','소형홀','손잡이') and o['v'] in BAD: o['fv']='원래 안 그리는 종류(사용자 판정)'
        if k=='명판홀' and x['true']:
            r=pos[(x['doc'],x['pi'],oi)]; oth=[v for d,v in GV if d!=x['doc']]
            sh=float(np.mean([v<=r['v']+0.05 for v in oth])); o['vpos']=r['v']; o['vshare']=sh
            if sh<0.05: o['fv']='질문(명판홀 위치)'
pickle.dump(conf,open('res/dv8.pkl','wb'))
V=[x for x in conf if x['true']]; O=[o for x in V for o in x['ob']]
c=collections.Counter(o['fv'] for o in O); print(c)
FL=lambda o:o['fv'] in BAD; Q=lambda o:o['fv'].startswith('질문')
fd=[x for x in V if any(FL(o) for o in x['ob'])]; qd=[x for x in V if any(Q(o) for o in x['ob'])]
print('flag objs',sum(map(FL,O)),'doors',len(fd),'drawings',len({x['doc'] for x in fd}),'| question objs',sum(map(Q,O)),'doors',len(qd),'drawings',len({x['doc'] for x in qd}))
for k,v in collections.Counter(o['sig'] for o in O if FL(o)).most_common(12): print(v,k)
