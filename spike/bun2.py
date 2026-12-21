import pickle,collections,numpy as np,zlib,sys
sys.path.insert(0,'/tmp/full'); import bun
from door import D
from sklearn.ensemble import GradientBoostingClassifier
doors=pickle.load(open('res/bun.pkl','rb')); DEV=pickle.load(open('res/dev.pkl','rb'))
fam=collections.defaultdict(list)
for d in doors: fam[(d['t'],d['w'],d['h'])].append(d)
df=collections.Counter(k for v in DEV.values() for k in v['asm']); N=len(DEV)
def vec(n): return {k:np.log(N/df[k]) for k in DEV[n]['asm']}
V={n:vec(n) for n in DEV}; NORM={n:np.sqrt(sum(x*x for x in v.values())) or 1 for n,v in V.items()}
def cos(a,b):
    va,vb=V[a],V[b]
    if len(va)>len(vb): va,vb=vb,va
    return sum(x*vb.get(k,0) for k,x in va.items())/(NORM[a]*NORM[b])
SIM={}
def sim(a,b):
    k=(a,b) if a<b else (b,a)
    if k not in SIM: SIM[k]=cos(a,b)
    return SIM[k]
def same(v,B): return len(v)==len(B) and all(bun.has(set(v),b) for b in B)
# shape-global slot unknown analysis
allsig=collections.defaultdict(set)
for d in doors:
    for b in d['B']: allsig[b[0]].add(d['doc'])
rows=[]; F_=[];y_=[];g_=[];di_=[]
st=collections.Counter()
for i,d in enumerate(doors):
    n=d['doc']; m=D[n]['meta']
    F=[e for dw in (-1,0,1) for dh in (-1,0,1) for e in fam.get((d['t'],d['w']+dw,d['h']+dh),[]) if e['doc']!=n]
    if not F: st['nofam']+=1; continue
    var=collections.defaultdict(list)
    for e in F: var[frozenset(e['B'])].append(e['doc'])
    known=all(len(allsig[b[0]]-{n})>0 for b in d['B']); st['shapes_known']+=known
    for v,docs in var.items():
        ds=set(docs); sims=[sim(n,x) for x in ds]
        F_.append([len(docs)/len(F),len(ds),len(F),len(var),sum(D[x]['meta']['cust']==m['cust'] for x in ds),sum(D[x]['meta']['cust']==m['cust'] for x in ds)/max(1,sum(D[e['doc']]['meta']['cust']==m['cust'] for e in F)),sum(D[x]['meta']['typ']==m['typ'] for x in ds)/len(ds),max(sims),float(np.mean(sorted(sims)[-3:])),sum(D[x]['meta'].get('faces')==m.get('faces') for x in ds)/len(ds),len(v)])
        y_.append(same(v,d['B'])); g_.append(zlib.crc32(n.encode())%5); di_.append(i)
F_=np.array(F_,float); y_=np.array(y_); g_=np.array(g_); di_=np.array(di_); pr=np.zeros(len(y_))
for k in range(5):
    M=GradientBoostingClassifier(n_estimators=200,max_depth=3,learning_rate=0.05,subsample=0.8,random_state=0).fit(F_[g_!=k],y_[g_!=k]); pr[g_==k]=M.predict_proba(F_[g_==k])[:,1]
res={}
for i in np.unique(di_):
    m=np.where(di_==i)[0]; j=m[pr[m].argmax()]; jm=m[F_[m,0].argmax()]; js=m[F_[m,7].argmax()]
    res[i]=dict(nn=bool(y_[j]),conf=float(pr[j]),mode=bool(y_[jm]),simtop=bool(y_[js]),ceil=bool(y_[m].any()),nvar=len(m))
pickle.dump(res,open('res/bun2.pkl','wb'))
n=len(doors); A=lambda k:sum(r[k] for r in res.values())
print(dict(st),'doors',n,'with family',len(res)); print('ceiling',A('ceil'),round(100*A('ceil')/n,1),'| most common',A('mode'),round(100*A('mode')/n,1),'| most similar drawing',A('simtop'),round(100*A('simtop')/n,1),'| learned chooser',A('nn'),round(100*A('nn')/n,1))
ty=collections.defaultdict(collections.Counter)
for i,r in res.items():
    t=D[doors[i]['doc']]['meta']['typ']; ty[t]['n']+=1
    for k in ('ceil','mode','simtop','nn'): ty[t][k]+=r[k]
for t,v in ty.items(): print(t,dict(v))
for th in (0.5,0.8,0.9,0.95):
    s=[r for r in res.values() if r['conf']>=th]; print('conf>=',th,len(s),round(100*np.mean([r['nn'] for r in s]),1))
M=GradientBoostingClassifier(n_estimators=200,max_depth=3,learning_rate=0.05,random_state=0).fit(F_,y_); nm=['share','ndocs','famsize','nvar','samecust_n','samecust_share','sametype','maxsim','top3sim','samefaces','nbundles']; print(sorted(zip(np.round(M.feature_importances_,2),nm),reverse=True)[:6])
