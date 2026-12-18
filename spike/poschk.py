import pickle,sys,collections,numpy as np,itertools,csv,math,random
sys.argv=['x']; 
D=pickle.load(open('res/docs3.pkl','rb')); POS=pickle.load(open('res/pos.pkl','rb')); AS=pickle.load(open('res/assoc.pkl','rb'))
QOF={r[0]:r[2] for r in AS if r[1]>=0.4}
R=pickle.load(open('res/ch.pkl','rb')); res,fold=pickle.load(open('res/chnn3.pkl','rb'))
GOODQ=None
def test(n,P_by,restrict=None):
    tot=ok=0; bad=[]
    for p,P in P_by.items():
        q=QOF.get(p, p if p in POS[n][0] else None)
        if q is None or (restrict and q not in restrict) or len(P)<2 or len(P)>12: continue
        ds=[float(np.hypot(a[0]-b[0],a[1]-b[1])) for a,b in itertools.combinations(P,2)]; ds=[x for x in ds if x>30]
        if not ds: continue
        A=np.array(POS[n][0].get(q,[]))[:80]; tot+=1
        if len(A)<2: bad.append(q); continue
        d=np.sqrt(((A[:,None]-A[None])**2).sum(-1)); d=d[np.triu_indices(len(A),1)]
        if all(np.any(np.abs(d-x)<=1) for x in ds): ok+=1
        else: bad.append(q)
    return tot,ok,bad
# 1) reliable device types: own-drawing pass rate >=0.8 with n>=30
st=collections.defaultdict(lambda:[0,0])
for n in D:
    for pi,bl in POS[n][1].items():
        for p,P in bl.items():
            t,o,b=test(n,{p:P})
            if t: q=QOF.get(p,p); st[q][0]+=1; st[q][1]+=o
GOOD={q for q,(a,b) in st.items() if a>=30 and b/a>=0.8}; print('reliable device types',len(GOOD),sorted(GOOD)[:30])
# 2) as error detector for the chosen pattern
def ppos(m,pn):
    for i,p in enumerate(D[m]['parts']):
        if p.get('pn')==pn and p.get('bb'): return POS[m][1].get(i,{})
    return {}
c=collections.Counter()
for i,r in enumerate(R):
    ch=r['c'][res[i][0]]; t,o,b=test(r['doc'],ppos(ch['docs'][0],r['pn']),GOOD)
    if not t: c['na']+=1; c['na_ok']+=ch['both']; continue
    k='pass' if o==t else 'fail'; c[k]+=1; c[k+'_ok']+=ch['both']; c[k+'_hole']+=ch['hole']
print(dict(c)); 
for k in ('na','pass','fail'): print(k,c[k],round(100*c[k+'_ok']/max(1,c[k]),1))
# 3) suspects in past drawings: parts whose own footprints do not fit own assembly (reliable types only)
rows=[['도면','품번','두께','긴변','짝이 안 맞는 기기 블록']]; chk=0
for n in D:
    for pi,bl in POS[n][1].items():
        t,o,b=test(n,bl,GOOD); chk+=t
        if b: p=D[n]['parts'][pi]; rows.append([D[n]['meta']['name'],p.get('pn') or '(품번 없음)',p['t'],p['L'],', '.join(b)])
print('checks',chk,'suspects',len(rows)-1,'docs',len(set(r[0] for r in rows[1:])))
pickle.dump((sorted(GOOD),rows,dict(c),{q:v for q,v in st.items()}),open('res/poschk.pkl','wb'))
fix=0;n_f=0;new_ok=0;old_ok=0;none_pass=0; FIX={}
for i,r in enumerate(R):
    ch=r['c'][res[i][0]]; t,o,b=test(r['doc'],ppos(ch['docs'][0],r['pn']),GOOD)
    if not t or o==t: continue
    n_f+=1; old_ok+=ch['both']
    ps=[]
    for j,c2 in enumerate(r['c']):
        t2,o2,_=test(r['doc'],ppos(c2['docs'][0],r['pn']),GOOD)
        if t2 and o2==t2: ps.append((c2['share'],j))
    if ps: j=max(ps)[1]; new_ok+=r['c'][j]['both']; FIX[i]=j
    else: none_pass+=1; new_ok+=ch['both']
print('fails',n_f,'old ok',old_ok,'after re-pick ok',new_ok,'no passing candidate',none_pass)
pickle.dump(FIX,open('res/posfix.pkl','wb'))
