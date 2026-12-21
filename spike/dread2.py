import pickle,collections,numpy as np,io,contextlib
with contextlib.redirect_stdout(io.StringIO()):
    import doorpick as dp, doorpick2 as d2, dread0
from door import D
R=pickle.load(open('res/dread.pkl','rb')); PR=dread0.PR
def cat(n,q):
    cand=[x for x in dread0.doors if x[0]!=n and x[1]['t']==q['t'] and abs(x[1]['w']-q['w'])<=1 and abs(x[1]['h']-q['h'])<=1]
    if not cand: return '4'
    if any(d2.same(q,x[1]) for x in cand): return '1'
    e=dread0.split(q)[0]; return '2' if any(dread0.eq(e,dread0.split(x[1])[0]) for x in cand) else '3'
st=collections.Counter(); T=collections.defaultdict(collections.Counter); preds=[]
for n,A,parts in dp.X:
    P=[]
    for ki,v,nh,ri,t,r,newH in R.get(n,[]):
        q=dp.LIB[dp.KEYS[ki]]['q']; P.append(dict(tq=q,hq=dict(t=q['t'],w=q['w'],h=q['h'],H=newH),v=v,nh=nh,r=r,ki=ki,nd=len(dp.LIB[dp.KEYS[ki]]['docs']-{n})))
    P.sort(key=lambda p:(-p['v'],-p['v']/p['nh'],-p['nd'])); top=[]
    for p in P:
        if all(d2.iou(p['r'],q['r'])<0.5 for q in top): top.append(p)
    for p in top:
        p['ok_t']=any(d2.same(q,p['tq']) for q in parts); p['ok_h']=any(d2.same(q,p['hq']) for q in parts); p['doc']=n; preds.append(p)
    ty=D[n]['meta']['typ']
    for q in parts:
        if PR[(n,q['pi'])]<0.5: continue
        c=cat(n,q); a=any(d2.same(q,p['tq']) for p in top); b=any(d2.same(q,p['hq']) for p in top); b2=any(d2.same(q,p['hq']) for p in P)
        for k in (c,'all'): st[k,'n']+=1; st[k,'tmpl']+=a; st[k,'hyb']+=b; st[k,'either']+=a or b; st[k,'hyb_any']+=b2
        T[ty]['n']+=1; T[ty]['tmpl']+=a; T[ty]['either']+=a or b
pickle.dump(preds,open('res/dread2.pkl','wb'))
for k in ('1','2','3','4','all'): print(k,'doors',st[k,'n'],'template pick',st[k,'tmpl'],'view-read',st[k,'hyb'],'either',st[k,'either'],'view-read any candidate',st[k,'hyb_any'])
for t,v in T.items(): print(t,dict(v))
n=len(preds); print('top placements',n,'template ok',sum(p['ok_t'] for p in preds),'view-read ok',sum(p['ok_h'] for p in preds),'either',sum(p['ok_t'] or p['ok_h'] for p in preds))
