import pickle,re,collections,csv,statistics
DOCS=pickle.load(open('/tmp/full/res/docs.pkl','rb'))
occ=collections.defaultdict(list)  # pn -> list of (doc,L,W,t,q)
for n,d in DOCS.items():
    seen=set()
    for p in d['parts']:
        if p['pn'] and p['L']:
            k=(p['pn'],p['L'],p['W'])
            if k in seen: continue   # same part repeated in same drawing counts once
            seen.add(k); occ[p['pn']].append((n,p['L'],p['W'],p['t'],p['q']))
N=sum(len(v) for v in occ.values()); print('distinct pn',len(occ),'occurrences(dedup in doc)',N)
ndocs={pn:len(set(o[0] for o in v)) for pn,v in occ.items()}
print('pn in 1 doc',sum(1 for k in ndocs.values() if k==1),'2-4',sum(1 for k in ndocs.values() if 2<=k<=4),'5-19',sum(1 for k in ndocs.values() if 5<=k<=19),'20+',sum(1 for k in ndocs.values() if k>=20))
# --- copy baseline (leave-one-drawing-out), overall and same cust+type
def loo(ctx):
    hit=miss=nod=0
    for pn,v in occ.items():
        for n,L,W,t,q in v:
            o=[(a,b) for m,a,b,_,_ in v if m!=n and (ctx is None or ctx(DOCS[m]['meta'],DOCS[n]['meta']))]
            if not o: nod+=1; continue
            g=collections.Counter(o).most_common(1)[0][0]
            if abs(g[0]-L)<=0.5 and abs(g[1]-W)<=0.5: hit+=1
            else: miss+=1
    return hit,miss,nod
for name,ctx in [('any',None),('same type',lambda a,b:a['typ']==b['typ']),('same cust+type',lambda a,b:a['typ']==b['typ'] and a['cust']==b['cust'])]:
    h,m,nd=loo(ctx); print('COPY',name,h,m,nd,round(h/(h+m),3))
# --- stability
stable=[];varied=[]
for pn,v in occ.items():
    if ndocs[pn]>=3:
        c=collections.Counter((a,b) for _,a,b,_,_ in v); top=c.most_common(1)[0][1]/len(v)
        (stable if top>=0.95 else varied).append(pn)
print('pn in>=3 docs',len(stable)+len(varied),'stable',len(stable),'varied',len(varied))
# thickness conflicts
tc=[pn for pn,v in occ.items() if ndocs[pn]>=3 and len(set(o[3] for o in v))>1]
print('pn w/ multiple thickness',len(tc))
# --- rule induction per pn per dimension
def induce(samples, exclude=None):
    # samples: list of (doc,value); returns best ('const',val,cov) or ('enc',c,cov)
    S=[s for s in samples if s[0]!=exclude]
    if len(S)<3: return None
    vals=collections.Counter(v for _,v in S); mv,mc=vals.most_common(1)[0]
    best=('const',mv,mc/len(S))
    cc=collections.Counter()
    for n,v in S:
        cs=set(round(v-e,1) for e in DOCS[n]['adims'] if abs(v-e)<=400)
        for c in cs: cc[c]+=1
    if cc:
        # prefer small |c| on ties
        c,k=max(cc.items(),key=lambda x:(x[1],-abs(x[0])))
        expl=set(v for n,v in S if any(abs(v-c-e)<=0.15 for e in DOCS[n]['adims']))
        if k/len(S)>best[2]+1e-9 and len(expl)>=2: best=('enc',c,k/len(S))
    return best
def predict_ok(rule,n,v):
    if rule is None: return None
    if rule[0]=='const': return abs(v-rule[1])<=0.5
    return any(abs(v-rule[1]-e)<=0.15 for e in DOCS[n]['adims'])
res=collections.Counter(); rules={}; chance=collections.Counter()
for pn,v in occ.items():
    if ndocs[pn]<4: res['too_few']+=len(v); continue
    SL=[(o[0],o[1]) for o in v]; SW=[(o[0],o[2]) for o in v]
    rules[pn]=(induce(SL),induce(SW))
    for n,L,W,t,q in v:
        rl=induce(SL,exclude=n); rw=induce(SW,exclude=n)
        a=predict_ok(rl,n,L); b=predict_ok(rw,n,W)
        if a is None or b is None: res['too_few']+=1; continue
        kinds=tuple(sorted((rl[0],rw[0])))
        res[('ok' if (a and b) else 'fail')+':'+'+'.join(kinds)]+=1
        # chance baseline for enc rules: shift c by 7.3
        for r,val in ((rl,L),(rw,W)):
            if r[0]=='enc':
                chance['n']+=1; chance['hit']+=any(abs(val-(r[1]+7.3)-e)<=0.15 for e in DOCS[n]['adims'])
print(dict(res)); print('chance',dict(chance))
tot=sum(v for k,v in res.items() if k!='too_few'); okc=sum(v for k,v in res.items() if k.startswith('ok'))
print('LOO rule accuracy',okc,tot,round(okc/tot,3),'too_few',res['too_few'])
rk=collections.Counter((r[0][0] if r[0] else None, r[1][0] if r[1] else None) for r in rules.values()); print(rk)
# examples of enc rules with high coverage
ex=[(len(occ[pn]),pn,r) for pn,r in rules.items() if r[0] and r[0][0]=='enc' and r[0][2]>=0.9]
ex.sort(reverse=True)
for e in ex[:25]: print(e, collections.Counter(o[1] for o in occ[e[1]]).most_common(4))
pickle.dump((dict(occ),rules,stable,varied),open('/tmp/full/res/rules.pkl','wb'))
