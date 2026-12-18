import pickle,collections,sys,numpy as np
sys.path.insert(0,'/tmp/full'); import gm,hp
D=pickle.load(open('res/docs3.pkl','rb')); G0=pickle.load(open('res/geo0.pkl','rb'))
E=pickle.load(open('res/e2e2.pkl','rb')); PL=pickle.load(open('res/plist.pkl','rb')); PL0=pickle.load(open('res/plist0.pkl','rb')); rows0,_=pickle.load(open('res/nopn.pkl','rb'))
T=collections.defaultdict(lambda:collections.Counter()); O='RWG'
for r in E:
    t=D[r['doc']]['meta']['typ']; ps,sc=PL[r['doc']]; inl=r['pn'] in ps
    for k in (t,'전체'):
        T[k]['n_named']+=1; T[k]['named_ok']+=inl and r['both']; T[k]['named_hole']+=inl and r['hole_t']
        if inl:
            v=O[min(O.index(r['v']),O.index('G' if sc[r['pn']]>=0.9 else 'W'))]; T[k]['v'+v]+=1; T[k]['ok'+v]+=r['both']
bykey=collections.defaultdict(list)
for r in rows0: bykey[r[2]].append((r[0],r[1]))
for r in rows0:
    n,i,k=r[0],r[1],r[2]; t=D[n]['meta']['typ']; ps,sc=PL0[n]; inl=k in ps; ok=False
    if inl:
        m,j=next(x for x in bykey[k] if x[0]!=n); c=gm.compare(G0[m][j],G0[n][i]); ok=c[0] and c[1]
    for kk in (t,'전체'):
        T[kk]['n_un']+=1; T[kk]['un_hole']+=inl; T[kk]['un_ok']+=ok
        if inl: v='G' if sc[k]>=0.9 else 'W'; T[kk]['uv'+v]+=1; T[kk]['uok'+v]+=ok
pickle.dump({k:dict(v) for k,v in T.items()},open('res/glob4.pkl','wb'))
for k,v in T.items():
    n=v['n_named']+v['n_un']
    print(k,'named',v['n_named'],'all-ok',round(100*v['named_ok']/v['n_named'],1),'| unnamed',v['n_un'],'size+holes',round(100*v['un_hole']/max(1,v['n_un']),1),'all-ok',round(100*v['un_ok']/max(1,v['n_un']),1),'| total all-ok',round(100*(v['named_ok']+v['un_ok'])/n,1))
v=T['전체']
for x in 'GWR': print('named',x,v['v'+x],round(100*v['ok'+x]/max(1,v['v'+x]),1))
for x in 'GW': print('unnamed',x,v['uv'+x],round(100*v['uok'+x]/max(1,v['uv'+x]),1))
