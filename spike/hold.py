import pickle,collections,random,sys,math,re
DOCS=pickle.load(open('/tmp/full/res/docs.pkl','rb'))
seed=20261217; rng=random.Random(seed); keys=sorted(DOCS); H=rng.choice(keys)
hd=DOCS[H]; print('held',hd['meta']['month'],hd['meta']['name'],len(hd['parts']))
occ=collections.defaultdict(list)
for n,d in DOCS.items():
    if n==H: continue
    seen=set()
    for p in d['parts']:
        if p['pn'] and p['L']:
            k=(p['pn'],p['L'],p['W'])
            if k in seen: continue
            seen.add(k); occ[p['pn']].append((n,p['L'],p['W']))
def induce(S):
    vals=collections.Counter(v for _,v in S); mv,mc=vals.most_common(1)[0]; best=('const',mv,mc/len(S))
    cc=collections.Counter()
    for n,v in S:
        for c in set(round(v-e,1) for e in DOCS[n]['adims'] if abs(v-e)<=400): cc[c]+=1
    if cc:
        c,k=max(cc.items(),key=lambda x:(x[1],-abs(x[0])))
        expl=set(v for n,v in S if any(abs(v-c-e)<=0.15 for e in DOCS[n]['adims']))
        if k/len(S)>best[2]+1e-9 and len(expl)>=2: best=('enc',c,k/len(S),mv)
    return best
def ok(r,n,v):
    if r[0]=='const': return abs(v-r[1])<=0.5
    return any(abs(v-r[1]-e)<=0.15 for e in DOCS[n]['adims'])
def pred(r):
    if r[0]=='const': return r[1]
    cands=[e+r[1] for e in hd['adims']]
    return round(min(cands,key=lambda x:abs(x-r[3])),1) if cands else None
def rtxt(r):
    if r[0]=='const': return '고정'
    return '조립도치수%+g'%r[1] if r[1] else '조립도치수'
out=[];seen=set()
for p in hd['parts']:
    if not p['L']: continue
    k=(p['pn'],p['L'],p['W'],p['t'])
    if k in seen: continue
    seen.add(k)
    pn=p['pn']; v=occ.get(pn,[]) if pn else []
    nd=len(set(o[0] for o in v))
    if not pn: out.append(dict(p=p,verdict='R',why='품번 없음',pl=None,pw=None)); continue
    if nd<4: out.append(dict(p=p,verdict='R',why='과거 %d건뿐'%nd,pl=None,pw=None)); continue
    rl=induce([(o[0],o[1]) for o in v]); rw=induce([(o[0],o[2]) for o in v])
    both=sum(ok(rl,o[0],o[1]) and ok(rw,o[0],o[2]) for o in v)/len(v)
    ver='G' if both>=0.95 else 'W' if both>=0.8 else 'R'
    out.append(dict(p=p,verdict=ver,why='과거 %d건, 일치율 %d%%'%(nd,round(both*100)),pl=pred(rl),pw=pred(rw),rl=rtxt(rl),rw=rtxt(rw)))
for o in out:
    o['hit']=None if o['pl'] is None or o['pw'] is None else (abs(o['pl']-o['p']['L'])<=0.5 and abs(o['pw']-o['p']['W'])<=0.5)
st=collections.Counter((o['verdict'],o['hit']) for o in out); print(st)
pickle.dump((H,hd['meta'],out,seed),open('/tmp/full/res/hold.pkl','wb'))
