# score one drawing with the trained network (cwd = work folder): python3 nntest.py <id>
import sys,pickle; sys.path.insert(0,'/tmp/full'); n=sys.argv[1]
import nnpos,nntrain,numpy as np
m_=pickle.load(open('/tmp/full/res/pos_model.pkl','rb')); ps,rep=m_['nets'],m_['rep']; B=nnpos.bydoc()[n]; _,R=nnpos.work((n,B,0,0)); T=np.array([t[0] for r in R for t in r[2]]);M=np.array([t[1] for r in R for t in r[2]]);G=np.array([t[2] for r in R for t in r[2]]); z=nntrain.pred(ps,T,M,G); i=0; o=[]
for k,_,t,y in R: o.append((float(z[i:i+len(y)].max()),k,nnpos.PN[k],nnpos.IT[k][2],round(nnpos.IT[k][3]['w'],1),round(nnpos.IT[k][3]['h'],1),nnpos.TYPE[k])); i+=len(y)
o.sort(reverse=True); print(rep); W={(3.2,2193.0,280.0),(2.3,1569.4,150.4),(2.0,1125.4,317.8),(2.3,2040.0,159.2),(2.3,2040.0,184.2),(2.0,1265.4,917.8)}
for q,a in enumerate(o):
    if q<12 or tuple(a[3:6]) in W: print(q+1,'/',len(o),a,'<<<' if tuple(a[3:6]) in W else '')
