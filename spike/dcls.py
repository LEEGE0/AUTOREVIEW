import pickle,collections,numpy as np,io,contextlib,csv,os
with contextlib.redirect_stdout(io.StringIO()):
    import doorpick as dp, cls15
from door import D
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier,export_text
AL=cls15.AL
def feat(q):
    H=q['H'].astype(float); w=max(q['w'],q['h']); h=min(q['w'],q['h']); d=H[:,2]
    if q['w']>=q['h']: x,y=H[:,0],H[:,1]
    else: x,y=H[:,1],H[:,0]
    e=np.minimum.reduce([x,w-x,y,h-y]); inner=e>60
    cx=np.abs(x[inner]-w/2)/w if inner.any() else np.array([0.5])
    return [q['t'],w,h,w/h,len(H),int(inner.sum()),float(inner.mean()),float(d.max()),int((d>=20).sum()),int(((d>=8)&(d<20)).sum()),int((d<4).sum()),len(set(np.round(d,1))),float(cx.mean()),float(np.ptp(x[inner])/w) if inner.any() else 0,float(np.ptp(y[inner])/h) if inner.any() else 0,int(q['pn'] is not None)]
NAMES=['두께','긴변','짧은변','비율','타공수','안쪽타공수','안쪽비율','최대지름','지름20이상','지름8~20','지름4미만','지름종류','중심에서거리','안쪽타공 가로퍼짐','안쪽타공 세로퍼짐','품번있음']
S={}
for ring,n,p,s in AL:
    k=cls15.base(p) or cls15.lab7[p['ki']]
    if k!='미정': S[p['ki']]=(k,dp.LIB[dp.KEYS[p['ki']]]['q'])
X=np.array([feat(q) for k,q in S.values()]); y=np.array([k=='도어' for k,q in S.values()]); fam=np.array([hash((q['t'],round(max(q['w'],q['h'])/50),q['pn'] is not None and q['pn'][:6])) for k,q in S.values()])
print('labelled shapes',len(y),'door',int(y.sum()),'families',len(set(fam)))
pred=np.zeros(len(y)); 
for f in set(fam):
    m=fam==f
    if y[~m].min()==y[~m].max(): continue
    pred[m]=GradientBoostingClassifier(n_estimators=150,max_depth=2,learning_rate=0.05,random_state=0).fit(X[~m],y[~m]).predict_proba(X[m])[:,1]
pb=pred>=0.5; print('leave-family-out: accuracy',round(100*(pb==y).mean(),1),'door recall',round(100*(pb&y).sum()/y.sum(),1),'door precision',round(100*(pb&y).sum()/max(1,pb.sum()),1))
t=DecisionTreeClassifier(max_depth=3,min_samples_leaf=3,random_state=0).fit(X,y); print(export_text(t,feature_names=NAMES)); print('tree train acc',round(100*t.score(X,y),1))
M=GradientBoostingClassifier(n_estimators=150,max_depth=2,learning_rate=0.05,random_state=0).fit(X,y); print(sorted(zip(np.round(M.feature_importances_,2),NAMES),reverse=True)[:6])
pickle.dump((M,NAMES),open('res/dcls.pkl','wb'))
# apply to all big parts
rows=[]; per=collections.Counter(); 
for n,A,parts in dp.X:
    for q in parts:
        pr=float(M.predict_proba([feat(q)])[0,1]); rows.append((n,q['pi'],q['pn'],q['t'],round(float(q['w'])),round(float(q['h'])),len(q['H']),pr))
        if pr>=0.5: per[n]+=1
pickle.dump(rows,open('res/dcls_all.pkl','wb'))
pd=[r for r in rows if r[7]>=0.5]; print('all big parts',len(rows),'predicted door',len(pd),'drawings with >=1',len(per)); print('named among predicted',collections.Counter((r[2] or '무품번')[:6] for r in pd).most_common(12))
faces=collections.defaultdict(list)
for n in D: faces[D[n]['meta'].get('faces')].append(per.get(n,0))
print({k:(len(v),round(float(np.mean(v)),1)) for k,v in sorted(faces.items(),key=lambda x:str(x[0]))})
