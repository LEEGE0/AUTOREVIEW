import pickle,collections,random,itertools,numpy as np,sys
D=pickle.load(open('/tmp/full/res/docs3.pkl','rb')); G=pickle.load(open('/tmp/full/res/geo.pkl','rb'))
def spac(g):
    S=set(); C=g['C']
    for ax in (0,1):
        rows=collections.defaultdict(list)
        for c in C: rows[round(c[1-ax])].append(c[ax])
        for r in rows.values():
            r=sorted(r)
            if len(r)>40: continue
            for i in range(len(r)):
                for j in range(i+1,len(r)):
                    d=r[j]-r[i]
                    if d>=100: S.add(round(d*2)/2)
    return S
def docsp(n,geos=None):
    sp={}
    for p,g in zip(D[n]['parts'],geos or G[n]):
        if g: sp.setdefault(p['pn'],set()).update(spac(g))
    return sp
def share(a,b): return bool(a&b)
def learn(SP,exclude=None,seed=0):
    rng=random.Random(seed); within=collections.Counter(); tot=collections.Counter()
    for n,sp in SP.items():
        if n==exclude: continue
        ks=sorted(k for k in sp if sp[k])
        for a,b in itertools.combinations(ks,2):
            tot[a,b]+=1; within[a,b]+=share(sp[a],sp[b])
    has=collections.defaultdict(list)
    for n,sp in SP.items():
        if n==exclude: continue
        for k,v in sp.items():
            if v: has[k].append(v)
    rules={}
    for (a,b),t in tot.items():
        if t<8 or within[a,b]/t<0.95: continue
        x=0;m=30
        for _ in range(m): x+=share(rng.choice(has[a]),rng.choice(has[b]))
        if x/m<=0.6: rules[a,b]=(t,within[a,b]/t,x/m)
    return rules
def check(sp,rules):
    V=[];ok=0
    for (a,b),r in rules.items():
        if sp.get(a) and sp.get(b):
            if share(sp[a],sp[b]): ok+=1
            else: V.append((a,b))
    return ok,V
if __name__=='__main__':
    SP={n:docsp(n) for n in D}; pickle.dump(SP,open('/tmp/full/res/sp.pkl','wb'))
    R=learn(SP); print('rules',len(R)); pickle.dump(R,open('/tmp/full/res/mate_rules.pkl','wb'))
    for k,v in sorted(R.items(),key=lambda x:-x[1][0])[:12]: print(k,v)
    # violations in past drawings (using all-data rules)
    tot=0; viol=[]
    for n,sp in SP.items():
        ok,V=check(sp,R); tot+=ok+len(V); viol+=[(n,)+v for v in V]
    print('checks',tot,'violations',len(viol),'docs with violation',len(set(v[0] for v in viol)))
    pickle.dump(viol,open('/tmp/full/res/mate_viol.pkl','wb'))
