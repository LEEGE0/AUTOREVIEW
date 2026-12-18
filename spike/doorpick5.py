import pickle,collections,numpy as np,io,contextlib,zlib
with contextlib.redirect_stdout(io.StringIO()):
    import doorpick as dp
from sklearn.ensemble import GradientBoostingClassifier
picks=pickle.load(open('res/doorpick3.pkl','rb')); XA={n:A for n,A,ps in dp.X}
F=[];y=[];g=[]
for p in picks:
    A=XA[p['doc']]; r=p['r']; ins=A[(A[:,0]>=r[0])&(A[:,0]<=r[2])&(A[:,1]>=r[1])&(A[:,1]<=r[3])]
    q=dp.LIB[dp.KEYS[p['ki']]]['q']; H=q['H']; e=np.minimum.reduce([H[:,0],q['w']-H[:,0],H[:,1],q['h']-H[:,1]])
    big=(ins[:,2]>=4.5).sum() if len(ins) else 0
    F.append([p['v'],p['nh'],p['v']/p['nh'],p['nd'],p['rivals'],p['v']-p['rv'],p['t'],p['w'],p['h'],len(ins),p['v']/max(1,len(ins)),float((e>60).mean()),len(set(np.round(H[:,2],1).tolist())),float(H[:,2].max()),p['pn'] is not None,big])
    y.append(p['ok']); g.append(zlib.crc32(p['doc'].encode())%5)
F=np.array(F,float); y=np.array(y); g=np.array(g); pr=np.zeros(len(y))
for k in range(5):
    m=GradientBoostingClassifier(n_estimators=200,max_depth=3,learning_rate=0.05,subsample=0.8,random_state=0).fit(F[g!=k],y[g!=k]); pr[g==k]=m.predict_proba(F[g==k])[:,1]
pickle.dump(pr,open('res/doorpick5.pkl','wb'))
for th in (0.3,0.5,0.7,0.8,0.9):
    m=pr>=th; print('score>=',th,'picks',int(m.sum()),'correct',int(y[m].sum()),'precision',round(100*y[m].mean(),1),'share of all correct',round(100*y[m].sum()/y.sum(),1))
m=GradientBoostingClassifier(n_estimators=200,max_depth=3,learning_rate=0.05,random_state=0).fit(F,y)
names=['matched','holes','ratio','docs','rivals','lead','t','w','h','viewcircles','explained','inner share','ndiam','maxdiam','named','bigcircles']
print(sorted(zip(np.round(m.feature_importances_,2),names),reverse=True)[:8])
