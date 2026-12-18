import pickle,collections,numpy as np
A=pickle.load(open('nn/result.pkl','rb')); R=pickle.load(open('res/ch.pkl','rb')); res,fold=pickle.load(open('res/chnn2.pkl','rb')); HP=pickle.load(open('res/hp.pkl','rb'))
def grp(rows):
    d=collections.defaultdict(list)
    for i,r in enumerate(rows): d[r['pn'],r['doc']].append(i)
    return d
ga=grp(A); gc=grp(R); gh=grp(HP)
occ=pickle.load(open('res/gocc.pkl','rb')); TOL=pickle.load(open('res/tol.pkl','rb'))
def sv(a): return 'G' if a['rule_v']=='G' else 'W' if (a['rule_v']=='W' or a['nn_conf']>=0.82) else 'R'
def gv_same(i):
    c=R[i]['c'][res[i][0]]; conf=res[i][1]
    return 'G' if conf>=0.99 and c['ntot']>=3 else 'W' if conf>=0.8 and c['ntot']>=2 else 'R'
order='RWG'
rows=[]
for k,ia in ga.items():
    ih=gh.get(k,[]); ic=gc.get(k,[])
    gl=[g for n,g in occ[k[0]] if n==k[1]]; assert len(gl)==len(ih)
    for i in ia:
        a=A[i]; j=next((x for x,g in enumerate(gl) if abs(g['w']-a['true'][0])<=0.11 and abs(g['h']-a['true'][1])<=0.11),None)
        h=HP[ih[j]] if j is not None else None
        if h is None or h['case']=='none': rows.append(dict(ai=i,tdoc=None,pn=k[0],doc=k[1],true=tuple(a['true']),sz=bool(a['nn_ok']),hole=False,hole_t=False,both=False,v='R',b_sz=bool(a['mode_ok']),b_hole=False,b_both=False,case='none')); continue
        if h['case']=='same':
            # find matching ch row (same order among 'same' cases)
            js=[x for x in range(len(ih)) if HP[ih[x]]['case']=='same'].index(j)
            ci=ic[js]; c=R[ci]['c'][res[ci][0]]; b=max(R[ci]['c'],key=lambda c:c['share'])
            tdoc=c['docs'][0]; gvv=gv_same(ci); hole,both,bh,bb=c['hole'],c['both'],b['hole'],b['both']; ht=hole or isinstance(TOL.get(ci),tuple)
        else:
            ht=h['hole']; tdoc=None; gvv=h['v']; hole,both=h['hole'],h['hole'] and h['line']; bh,bb=h['b_hole'],h['b_hole'] and h['b_line']
        v=order[min(order.index(sv(a)),order.index(gvv))]
        ok=bool(a['nn_ok'])
        rows.append(dict(ai=i,tdoc=tdoc,true=tuple(a['true']),hole_t=ok and ht,sz=ok,hole=ok and hole,both=ok and both,v=v,b_sz=bool(a['mode_ok']),b_hole=bool(a['mode_ok']) and bh,b_both=bool(a['mode_ok']) and bb,case=h['case'],pn=k[0],doc=k[1]))
pickle.dump(rows,open('res/e2e2.pkl','wb'))
N=len(rows); m=lambda k,s=rows:round(100*np.mean([r[k] for r in s]),1)
print('N',N)
print('new   : size',m('sz'),'size+holes',m('hole'),'size+holes+outline',m('both'))
print('copy  : size',m('b_sz'),'size+holes',m('b_hole'),'size+holes+outline',m('b_both'))
for v in 'GWR':
    s=[r for r in rows if r['v']==v]; print(v,len(s),round(100*len(s)/N,1),'size',m('sz',s),'holes',m('hole',s),'all',m('both',s))

print('tolerant holes (4/6/8): size+holes',m('hole_t'))
for v in 'GWR':
    s_=[r for r in rows if r['v']==v]; print(v,'holes tolerant',m('hole_t',s_))
