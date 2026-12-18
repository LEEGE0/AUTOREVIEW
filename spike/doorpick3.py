import pickle,collections,numpy as np,sys,io,contextlib
with contextlib.redirect_stdout(io.StringIO()):
    import doorpick as dp, doorpick2 as d2
from doorpick import X,LIB,KEYS
KEYS2,R=pickle.load(open('res/doorpick.pkl','rb')); picks=[]
for n,A,parts in X:
    P=[]
    for ki,v,nh,ri,t in R.get(n,[]):
        e=LIB[KEYS[ki]]; P.append(dict(q=e['q'],v=v,nh=nh,r=d2.rect(e['q'],ri,t),nd=len(e['docs']-{n}),ki=ki))
    P.sort(key=lambda p:(-p['v'],-p['v']/p['nh'],-p['nd'])); top=[]
    for p in P:
        if all(d2.iou(p['r'],q['r'])<0.5 for q in top): top.append(p)
    for p in top:
        riv=[q for q in P if q is not p and d2.iou(p['r'],q['r'])>=0.5 and not d2.same(p['q'],q['q'])]
        picks.append(dict(doc=n,v=p['v'],nh=p['nh'],nd=p['nd'],t=p['q']['t'],w=float(p['q']['w']),h=float(p['q']['h']),pn=p['q']['pn'],rivals=len(riv),rv=max([q['v'] for q in riv],default=0),ok=any(d2.same(q,p['q']) for q in parts),r=p['r'],ki=p['ki']))
pickle.dump(picks,open('res/doorpick3.pkl','wb'))
ok=np.array([p['ok'] for p in picks]); v=np.array([p['v'] for p in picks]); nh=np.array([p['nh'] for p in picks]); rv=np.array([p['rv'] for p in picks]); nd=np.array([p['nd'] for p in picks])
def show(name,m): print(name,'picks',int(m.sum()),'correct',int(ok[m].sum()),'precision',round(100*ok[m].mean(),1) if m.any() else '-')
show('all',v>0)
for a in (8,10,14,20): show('matched>=%d'%a,v>=a)
for a in (0.8,0.9,1.0): show('ratio>=%.1f'%a,v/nh>=a)
for a in (10,14): show('matched>=%d & ratio>=0.9'%a,(v>=a)&(v/nh>=0.9))
for a in (10,14): show('matched>=%d & ratio>=0.9 & lead>=2'%a,(v>=a)&(v/nh>=0.9)&(v-rv>=2))
show('matched>=10 & all holes',(v>=10)&(v==nh)); show('matched>=10 & all holes & lead>=2',(v>=10)&(v==nh)&(v-rv>=2)); show('nd>=2 & matched>=10 & ratio>=.9',(nd>=2)&(v>=10)&(v/nh>=0.9))
