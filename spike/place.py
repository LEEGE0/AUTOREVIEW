import pickle,collections,numpy as np,csv
D=pickle.load(open('res/docs3.pkl','rb')); POS=pickle.load(open('res/pos.pkl','rb')); AS=pickle.load(open('res/assoc.pkl','rb'))
GOOD=set(pickle.load(open('res/poschk.pkl','rb'))[0]); QOF={r[0]:r[2] for r in AS if r[1]>=0.4}
I=[]  # instances
for n in D:
    for pi,bl in POS[n][1].items():
        p=D[n]['parts'][pi]
        if not p.get('pn'): continue
        qs={}
        for b,cs in bl.items():
            q=QOF.get(b,b)
            if q in GOOD: qs.setdefault(q,[]).extend(cs)
        if len(qs)!=1: continue
        q,P=next(iter(qs.items())); P=np.array(P); x0,y0,x1,y1=p['bb']; P=P-[x0,y0]; w,h=x1-x0,y1-y0
        if h>w: P=P[:,::-1].copy(); w,h=h,w
        I.append(dict(n=n,pn=p['pn'],q=q,P=P,w=w,h=h,pi=pi))
by=collections.defaultdict(list)
for x in I: by[x['pn']].append(x)
def margins(x):
    P=x['P']; return (P[:,0].min(),x['w']-P[:,0].max(),P[:,1].min(),x['h']-P[:,1].max())
def match(Pp,Pt,w,h):
    if len(Pp)!=len(Pt): return False
    for fx in (0,1):
        for fy in (0,1):
            Q=Pp.copy()
            if fx: Q[:,0]=w-Q[:,0]
            if fy: Q[:,1]=h-Q[:,1]
            d=np.abs(Q[:,None]-Pt[None]).max(-1).min(1)
            if (d<=2).all(): return True
    return False
def place(x,train):
    """returns predicted footprint centers (in part coords) or None"""
    if len(train)<2: return None,'과거 사례 부족'
    ms=collections.Counter(tuple(round(v) for v in margins(t)) for t in train)
    cands=[m for m,c in ms.most_common(3)]
    A=np.array(POS[x['n']][0].get(x['q'],[]))
    if len(A)<1: return None,'조립도에 기기 없음'
    out=[]
    for m in cands:
        for (l,r,b,t) in ((m[0],m[1],m[2],m[3]),(m[1],m[0],m[2],m[3]),(m[0],m[1],m[3],m[2]),(m[1],m[0],m[3],m[2])):
            for sw in (0,1):  # assembly view may be rotated 90 deg relative to part
                sx,sy=x['w']-l-r,x['h']-b-t
                if sx<-1 or sy<-1: continue
                B=A[:,::-1] if sw else A
                for a in B:
                    ins=(B[:,0]>=a[0]-1)&(B[:,0]<=a[0]+sx+1)&(B[:,1]>=a[1]-1)&(B[:,1]<=a[1]+sy+1); S=B[ins]
                    if abs(S[:,0].max()-(a[0]+sx))>1 or abs(S[:,1].max()-(a[1]+sy))>1 or abs(S[:,1].min()-a[1])>1: continue
                    Pp=S-a+[l,b]; key=tuple(sorted((round(float(u)),round(float(v))) for u,v in Pp))
                    out.append((key,Pp))
            if out: break
        if out: break
    if not out: return None,'맞는 기기 묶음 없음'
    c=collections.Counter(k for k,_ in out); k=c.most_common(1)[0][0]
    return next(P for kk,P in out if kk==k),('유일' if len(c)==1 else '여러 후보 중 다수')
res=[]
for pn,v in by.items():
    for x in v:
        train=[t for t in v if t['n']!=x['n']]
        Pp,why=place(x,train)
        ok=Pp is not None and match(Pp,x['P'],x['w'],x['h'])
        # copy baseline: any past instance of same size → most common arrangement
        same=[t for t in train if abs(t['w']-x['w'])<=.5 and abs(t['h']-x['h'])<=.5]
        cb=False
        if same:
            c=collections.Counter(tuple(sorted((round(float(a)),round(float(b))) for a,b in t['P'])) for t in same); k=c.most_common(1)[0][0]
            t=next(t for t in same if tuple(sorted((round(float(a)),round(float(b))) for a,b in t['P']))==k); cb=match(t['P'],x['P'],x['w'],x['h'])
        res.append(dict(pn=pn,n=x['n'],pi=x['pi'],q=x['q'],k=len(x['P']),ok=ok,why=why,made=Pp is not None,copy=cb,uniq=why=='유일'))
pickle.dump(res,open('res/place.pkl','wb'))
N=len(res); m=lambda k,s=res:round(100*np.mean([r[k] for r in s]),1)
print('parts',N,'placed',m('made'),'placed correct (of all)',m('ok'),'copy correct',m('copy'))
mk=[r for r in res if r['made']]; print('precision when placed',m('ok',mk),'unique',len([r for r in mk if r['uniq']]),m('ok',[r for r in mk if r['uniq']]))
nc=[r for r in res if not r['copy']]; print('where copy fails',len(nc),'placement correct',m('ok',nc),'placed',m('made',nc))
print('either',round(100*np.mean([r['ok'] or r['copy'] for r in res]),1))
print(collections.Counter(r['why'] for r in res))
bq=collections.defaultdict(list)
for r in res: bq[r['q']].append(r)
for q,s in bq.items(): print(q,len(s),'place',m('ok',s),'copy',m('copy',s))
