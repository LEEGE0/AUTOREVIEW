import pickle,collections,numpy as np
from scipy.spatial import cKDTree
D=pickle.load(open('res/docs3.pkl','rb')); R=pickle.load(open('res/dv4c.pkl','rb'))
def grp(n):
    t=D[n]['meta']['typ']; return 'PKI/옥내' if t in('PKI','옥내') else t
def objs(x):
    xy=x['xy']; n=len(xy); par=list(range(n))
    def f(a):
        while par[a]!=a: par[a]=par[par[a]]; a=par[a]
        return a
    for i,j in cKDTree(xy).query_pairs(60): par[f(i)]=f(j)
    g=collections.defaultdict(list)
    for i in range(n): g[f(i)].append(i)
    out=[]
    for idx in g.values():
        c=collections.Counter(x['kl'][i] for i in idx); sig=tuple(sorted((k,min(v,8)) for k,v in c.items()))
        out.append(dict(idx=idx,sig=sig,fr=float(np.mean([x['m'][i] for i in idx])),n=len(idx),bb=(xy[idx,0].min(),xy[idx,1].min(),xy[idx,0].max(),xy[idx,1].max())))
    return out
A=[x for r in R for x in r[1] if x['nv']>0 and x['nI']>=3]
conf=[x for x in A if x['m'] is not None and x['s']>=5]
for x in conf: x['ob']=objs(x)
# reliability of each object signature, leaving the own drawing out
tot=collections.defaultdict(lambda:[0,0,set()]); own=collections.defaultdict(lambda:[0,0])
for x in conf:
    g=grp(x['doc'])
    for o in x['ob']:
        k=(g,o['sig']); t=o['fr']>=.7; tot[k][0]+=1; tot[k][1]+=t; tot[k][2].add(x['doc']); own[(x['doc'],k)][0]+=1; own[(x['doc'],k)][1]+=t
def rel(x,o):
    k=(grp(x['doc']),o['sig']); n=tot[k][0]-own[(x['doc'],k)][0]; m=tot[k][1]-own[(x['doc'],k)][1]; nd=len(tot[k][2]-{x['doc']})
    return (m/n if n else None),n,nd
for x in conf:
    for o in x['ob']:
        r,n,nd=rel(x,o); o['rel']=r; o['nrel']=n
        o['st']='믿을 근거 없음' if (r is None or n<10 or nd<3 or r<.9) else ('일치' if o['fr']>=.7 else '다름')
pickle.dump(conf,open('res/dv5b.pkl','wb'))
print('doors with FRONT/REAR view',len(A),'placed (>=5 exact)',len(conf))
for g in ('PKO','옥외','PKI/옥내','ALL'):
    B=[x for x in conf if g=='ALL' or grp(x['doc'])==g]; Aall=[x for x in A if g=='ALL' or grp(x['doc'])==g]
    O=[o for x in B for o in x['ob']]; c=collections.Counter(o['st'] for o in O)
    chk=[x for x in B if any(o['st']!='믿을 근거 없음' for o in x['ob'])]; full=[x for x in B if all(o['st']!='믿을 근거 없음' for o in x['ob'])]
    fl=[x for x in B if any(o['st']=='다름' for o in x['ob'])]
    print(g,'doors',len(Aall),'placed',len(B),'| objects',len(O),dict(c),'| checkable share of objects %.1f'%(100*(c['일치']+c['다름'])/max(1,len(O))),'| doors with >=1 checkable object',len(chk),'fully checkable',len(full),'| doors flagged',len(fl),'objects flagged',c['다름'])
