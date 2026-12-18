import pickle,collections,numpy as np
D=pickle.load(open('/tmp/full/res/docs3.pkl','rb'))
def frames(G):
    B=[g for g in G if g[2]-g[0]>=3000 and g[3]-g[1]>=2000 and g[2]-g[0]<60000 and g[4]=='INSERT']
    B.sort(key=lambda g:(g[2]-g[0])*(g[3]-g[1])); return B   # smallest first
def cls(views):
    u=[v.upper() for v in views]
    des=any(v.startswith('IN ') or ' IN ' in v or 'SECTION' in v for v in u); ref=any(('VIEW' in v) and not (v.startswith('IN ') or 'SECTION' in v) for v in u)
    if des and not ref: return 'D'
    if ref and not des: return 'R'
    if des and ref: return 'D' if sum(1 for v in u if v.startswith('IN ') or 'SECTION' in v)>=sum(1 for v in u if 'VIEW' in v)/2 else 'R'
    return 'O'
def work(n):
    G,T,Dm=pickle.load(open('/tmp/full/out/%s.pkl'%n,'rb')); F=frames(G)
    FC=[]
    for f in F:
        views=[t[2] for t in T if f[0]<=t[0]<=f[2] and f[1]<=t[1]<=f[3] and 'VIEW' in t[2].upper()]
        FC.append((f,cls(views)))
    used=[p['bb'] for p in D[n]['parts'] if p.get('bb')]
    def inpart(px,py): return any(b[0]-120<=px<=b[2]+120 and b[1]-120<=py<=b[3]+120 for b in used)
    src=collections.defaultdict(set)
    for d in Dm:
        if not (d[6].startswith('DIMENSION_LINEAR') or d[6].startswith('DIMENSION_ALIGNED')): continue
        m=d[0]
        if m<250 or inpart(d[1],d[2]) or inpart(d[3],d[4]): continue
        x,y=(d[1]+d[3])/2,(d[2]+d[4])/2; c='N'
        for f,k in FC:
            if f[0]<=x<=f[2] and f[1]<=y<=f[3]: c=k; break
        src[round(m,1)].add(c)
    return n,dict(src),collections.Counter(k for _,k in FC)
if __name__=='__main__':
    from multiprocessing import Pool
    with Pool(4) as p: R=p.map(work,sorted(D),chunksize=4)
    S={n:s for n,s,_ in R}; pickle.dump(S,open('/tmp/full/res/src.pkl','wb'))
    print('docs with ref frame',sum(1 for _,_,c in R if c['R']),'design frame',sum(1 for _,_,c in R if c['D']),'both',sum(1 for _,_,c in R if c['R'] and c['D']))
    tot=collections.Counter(); miss=0
    for n,s in S.items():
        miss+=len(set(D[n]['adims'])-set(s))
        for v,cs in s.items(): tot[''.join(sorted(cs))]+=1
    print('dim values by source',tot.most_common(),'adims not found',miss)
    # agreement: of ref dims, how many also appear in design; and reverse
    a=b=c=d=0; big=0; bigok=0
    for n,s in S.items():
        R_=[v for v,cs in s.items() if 'R' in cs]; D_=[v for v,cs in s.items() if 'D' in cs]
        if not R_ or not D_: continue
        a+=len(R_); b+=sum(1 for v in R_ if any(abs(v-x)<=0.15 for x in D_)); c+=len(D_); d+=sum(1 for v in D_ if any(abs(v-x)<=0.15 for x in R_))
        for v in sorted(R_)[-3:]: big+=1; bigok+=any(abs(v-x)<=0.15 for x in D_)
    print('ref dims also in design',round(100*b/a,1),'| design dims also in ref',round(100*d/c,1),'| 3 largest ref dims found in design',round(100*bigok/big,1))
