import pickle,re,collections,sys
DOCS=pickle.load(open('/tmp/full/res/docs2.pkl','rb'))
occ=collections.defaultdict(list)
for n,d in DOCS.items():
    seen=set()
    for p in d['parts']:
        if p['pn'] and p['L']:
            k=(p['pn'],p['L'],p['W'])
            if k in seen: continue
            seen.add(k); occ[p['pn']].append((n,p['L'],p['W'],p['t'],p['q']))
ndocs={pn:len(set(o[0] for o in v)) for pn,v in occ.items()}
def FE(n,mode):
    d=DOCS[n]
    if mode=='any': return {'치수':d['adims']}
    return d['feats']
def induce(S,mode,exclude=None):
    S=[s for s in S if s[0]!=exclude]
    if len(S)<3: return None
    vals=collections.Counter(v for _,v in S); mv,mc=vals.most_common(1)[0]
    best=('const',mv,mc/len(S),None,mv)
    if mode=='const': return best
    cc=collections.Counter()
    for n,v in S:
        ks=set()
        for f,E in FE(n,mode).items():
            for e in E:
                if abs(v-e)<=400: ks.add((f,round(v-e,1)))
        for k in ks: cc[k]+=1
    if cc:
        (f,c),k=max(cc.items(),key=lambda x:(x[1],-abs(x[0][1])))
        expl=set(v for n,v in S if any(abs(v-c-e)<=0.15 for e in FE(n,mode).get(f,())))
        if k/len(S)>best[2]+1e-9 and len(expl)>=2: best=('enc',c,k/len(S),f,mv)
    return best
def ok(r,n,v,mode):
    if r[0]=='const': return abs(v-r[1])<=0.5
    return any(abs(v-r[1]-e)<=0.15 for e in FE(n,mode).get(r[3],()))
def pred1(r,n,mode):
    if r[0]=='const': return r[1]
    c=[e+r[1] for e in FE(n,mode).get(r[3],())]
    return min(c,key=lambda x:abs(x-r[4])) if c else None
if __name__=='__main__':
    N=sum(len(v) for v in occ.values()); print('pn',len(occ),'occ',N)
    hit=miss=0
    for pn,v in occ.items():
        for n,L,W,t,q in v:
            o=[(a,b) for m,a,b,_,_ in v if m!=n]
            if not o: continue
            g=collections.Counter(o).most_common(1)[0][0]
            if abs(g[0]-L)<=0.5 and abs(g[1]-W)<=0.5: hit+=1
            else: miss+=1
    print('COPY',hit,miss,round(hit/(hit+miss),3))
    st=[pn for pn,v in occ.items() if ndocs[pn]>=3]
    print('>=3 docs',len(st),'stable',sum(1 for pn in st if collections.Counter((a,b) for _,a,b,_,_ in occ[pn]).most_common(1)[0][1]/len(occ[pn])>=0.95))
    for mode in ['const','any','feat']:
        res=collections.Counter(); p1=collections.Counter()
        for pn,v in occ.items():
            if ndocs[pn]<4: continue
            SL=[(o[0],o[1]) for o in v]; SW=[(o[0],o[2]) for o in v]
            for n,L,W,t,q in v:
                rl=induce(SL,mode,n); rw=induce(SW,mode,n)
                if rl is None or rw is None: continue
                res['set_ok' if ok(rl,n,L,mode) and ok(rw,n,W,mode) else 'set_fail']+=1
                a=pred1(rl,n,mode); b=pred1(rw,n,mode)
                p1['ok' if a is not None and b is not None and abs(a-L)<=0.5 and abs(b-W)<=0.5 else 'fail']+=1
        print(mode,dict(res),round(res['set_ok']/(res['set_ok']+res['set_fail']),3),'single-pred',round(p1['ok']/(p1['ok']+p1['fail']),3))
