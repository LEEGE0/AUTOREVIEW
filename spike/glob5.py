import pickle,collections,sys,numpy as np,io,contextlib
sys.path.insert(0,'/tmp/full'); import gm
with contextlib.redirect_stdout(io.StringIO()):
    import doorpick as dp, doorpick2 as d2
D=pickle.load(open('res/docs3.pkl','rb')); G0=pickle.load(open('res/geo0.pkl','rb'))
E=pickle.load(open('res/e2e2.pkl','rb')); PL=pickle.load(open('res/plist.pkl','rb')); PL0=pickle.load(open('res/plist0.pkl','rb')); rows0,_=pickle.load(open('res/nopn.pkl','rb'))
print(type(G0[rows0[0][0]]), rows0[0][:2], len(D[rows0[0][0]]['parts']))
picks=pickle.load(open('res/doorpick3.pkl','rb')); pr=pickle.load(open('res/doorpick5.pkl','rb')); by=collections.defaultdict(list)
for p,s in zip(picks,pr):
    if s>=0.5: by[p['doc']].append(dp.LIB[dp.KEYS[p['ki']]]['q'])
rec={(n,q['pi']):any(d2.same(q,c) for c in by[n]) for n,A,ps in dp.X for q in ps}
big={(n,q['pi']) for n,A,ps in dp.X for q in ps}
# named: map (doc,pn,size) -> recovered
recn=collections.Counter()
for (n,pi),v in rec.items():
    p=D[n]['parts'][pi]
    if v and p.get('pn'): recn[(n,p['pn'],round(max(p['L'],p['W'])),round(min(p['L'],p['W'])))]+=1
T=collections.defaultdict(collections.Counter)
for r in E:
    t=D[r['doc']]['meta']['typ']; ps,sc=PL[r['doc']]; inl=r['pn'] in ps; ok=bool(inl and r['both'])
    k=(r['doc'],r['pn'],round(max(r['true'])),round(min(r['true']))); up=ok
    if not ok and recn[k]>0: up=True
    for kk in (t,'전체'): T[kk]['n']+=1; T[kk]['ok']+=ok; T[kk]['up']+=up; T[kk]['gain_named']+=up and not ok
bykey=collections.defaultdict(list)
for r in rows0: bykey[r[2]].append((r[0],r[1]))
for r in rows0:
    n,i,k=r[0],r[1],r[2]; t=D[n]['meta']['typ']; ps,sc=PL0[n]; inl=k in ps; ok=False
    if inl:
        m,j=next(x for x in bykey[k] if x[0]!=n); c=gm.compare(G0[m][j],G0[n][i]); ok=bool(c[0] and c[1])
    up=ok or rec.get((n,i),False)
    for kk in (t,'전체'): T[kk]['n']+=1; T[kk]['ok']+=ok; T[kk]['up']+=up; T[kk]['gain_un']+=up and not ok; T[kk]['big']+=(n,i) in big
pickle.dump({k:dict(v) for k,v in T.items()},open('res/glob5.pkl','wb'))
for k,v in T.items(): print(k,'parts',v['n'],'v6 all-ok',round(100*v['ok']/v['n'],1),'with outline picks',round(100*v['up']/v['n'],1),'gain named',v['gain_named'],'unnamed',v['gain_un'])
