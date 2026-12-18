import pickle,collections,sys,numpy as np
sys.path.insert(0,'/tmp/full'); import gm,hp
D=pickle.load(open('res/docs3.pkl','rb')); G=pickle.load(open('res/geo.pkl','rb')); G0=pickle.load(open('res/geo0.pkl','rb')); occ=pickle.load(open('res/gocc.pkl','rb'))
E=pickle.load(open('res/e2e2.pkl','rb')); PL=pickle.load(open('res/plist.pkl','rb')); rows0,_=pickle.load(open('res/nopn.pkl','rb'))
isclv=lambda g:sum(1 for c in g['C'] if round(c[2],1)==0.5)>=6
strip=lambda g:dict(g,C=[c for c in g['C'] if round(c[2],1)!=0.5])
def key(t,g):
    best=None
    for fx in (0,1):
        for fy in (0,1):
            q=gm.flip(g,fx,fy); k=tuple(sorted((round(x),round(y),round(d,1)) for x,y,d in q['C']))
            if best is None or k<best: best=k
    return (t,round(g['w']),round(g['h']),best)
eh=collections.defaultdict(list)
for r in E: eh[r['doc'],r['pn']].append(r)
c=collections.Counter(); rows=[]
for n in D:
    for p,g in zip(D[n]['parts'],G[n]):
        if not g or not isclv(g): continue
        g=hp.canon(g); pn=p['pn']; e=next((r for r in eh[n,pn] if abs(r['true'][0]-g['w'])<=.11 and abs(r['true'][1]-g['h'])<=.11),None)
        res='빨강'; old=bool(e and e['both'] and pn in PL[n][0])
        if e and e['sz'] and e['tdoc'] and pn in PL[n][0]:
            t=[hp.canon(t) for m,t in occ[pn] if m==e['tdoc'] and hp.same(t,g)]
            if any(all(gm.compare(strip(x),strip(g))[:2]) for x in t): res='파랑'
        orc=any(all(gm.compare(strip(hp.canon(x)),strip(g))[:2]) for m,x in occ[pn] if m!=n and hp.same(hp.canon(x),g)); c['named_oracle']+=orc
        orc0=any(all(gm.compare(hp.canon(x),g)[:2]) for m,x in occ[pn] if m!=n and hp.same(hp.canon(x),g)); c['named_oracle_with_clover']+=orc0
        c['named',res]+=1; c['named_old_ok']+=old; rows.append((D[n]['meta']['name'],pn,g['w'],g['h'],res))
SK=collections.defaultdict(list); U=[]
for r in rows0:
    g=G0[r[0]][r[1]]
    if isclv(g): k=key(r[2][0],strip(g)); SK[k].append((r[0],r[1])); U.append((r,k))
for r,k in U:
    n=r[0]; g=G0[n][r[1]]; tw=next((x for x in SK[k] if x[0]!=n),None); res='빨강'
    if tw:
        q=gm.compare(strip(G0[tw[0]][tw[1]]),strip(g))
        if q[0] and q[1]: res='파랑'
    c['unnamed',res]+=1; c['unnamed_old_twin']+=len(set(x[0] for x in rows0 if False))  # placeholder
    rows.append((D[n]['meta']['name'],'(품번 없음)',g['w'],g['h'],res))
print(dict(c)); pickle.dump((dict(c),rows),open('res/clv.pkl','wb'))
