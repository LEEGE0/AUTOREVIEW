import pickle,collections,sys,numpy as np
sys.path.insert(0,'/tmp/full'); import gm
D=pickle.load(open('res/docs3.pkl','rb')); G1=pickle.load(open('res/geo.pkl','rb')); G0=pickle.load(open('res/geo0.pkl','rb'))
def key(t,g):
    best=None
    for fx in (0,1):
        for fy in (0,1):
            q=gm.flip(g,fx,fy); k=tuple(sorted((round(x),round(y),round(d,1)) for x,y,d in q['C']))
            if best is None or k<best: best=k
    return (t,round(g['w']),round(g['h']),best)
def fam(t,g): return (t,round(g['h']),tuple(sorted(collections.Counter(round(d,1) for x,y,d in g['C']).items())))
K0=collections.defaultdict(set); K1=collections.defaultdict(collections.Counter); F0=collections.defaultdict(set); rows=[]
for n in D:
    for p,g in zip(D[n]['parts'],G1[n]):
        if g: K1[key(p['t'],g)][p['pn']]+=1
    for i,(p,g) in enumerate(zip(D[n]['parts'],G0[n])):
        if g: k=key(p['t'],g); f=fam(p['t'],g); K0[k].add(n); F0[f].add(n); rows.append((n,i,k,f,g['w'],g['h'],len(g['C'])))
N=len(rows); named=0; pure=0; twin=0; famtwin=0; none=0; out=[]
for n,i,k,f,w,h,nc in rows:
    if nc==0 and False: pass
    a=k in K1; b=len(K0[k]-{n})>0; c=len(F0[f]-{n})>0
    if a:
        named+=1; top,cn=K1[k].most_common(1)[0]; pure+= cn/sum(K1[k].values())>=0.9; out.append((n,i,'품번 복원',top))
    elif b: twin+=1; out.append((n,i,'같은 형상 반복',None))
    elif c: famtwin+=1; out.append((n,i,'크기만 다른 같은 계열',None))
    else: none+=1; out.append((n,i,'이 공정에만 있음',None))
print('no-pn parts',N,'| identical to a named part',named,round(100*named/N,1),'(pure name',pure,') | repeats unnamed',twin,round(100*twin/N,1),'| same family diff size',famtwin,round(100*famtwin/N,1),'| one-off',none,round(100*none/N,1))
import statistics as st
for lab in ('품번 복원','같은 형상 반복','크기만 다른 같은 계열','이 공정에만 있음'):
    s=[(r[4],r[5],r[6]) for r,o in zip(rows,out) if o[2]==lab]; print(lab,len(s),'median size',st.median(x[0] for x in s),st.median(x[1] for x in s),'holes',st.median(x[2] for x in s))
print('pseudo families (unnamed exact, >=3 docs):',sum(1 for k,v in K0.items() if len(v)>=3 and k not in K1))
pickle.dump((rows,out),open('res/nopn.pkl','wb'))
# leave-one-doc-out validity of name recovery: for named parts, does key lookup (excluding own doc) return own pn?
ok=0;tot=0;cov=0
KD=collections.defaultdict(lambda:collections.defaultdict(collections.Counter))
for n in D:
    for p,g in zip(D[n]['parts'],G1[n]):
        if g: KD[key(p['t'],g)][n][p['pn']]+=1
for k,dd in KD.items():
    allc=collections.Counter()
    for c in dd.values(): allc.update(c)
    for n,c in dd.items():
        rest=allc-c
        for pn,q in c.items():
            tot+=q
            if rest: cov+=q; ok+=q*(rest.most_common(1)[0][0]==pn)
print('name recovery check on named parts: coverage',round(100*cov/tot,1),'accuracy when covered',round(100*ok/cov,1))
