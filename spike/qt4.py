# catch rate of the quantity check: change one EA label (+1 / x2 / removed duplicate-free) and run the same verdict
import pickle,collections,numpy as np,qt1,qt2
O=pickle.load(open('res/qt2.pkl','rb')); by={(o['doc'],o['k']):o for o in O}; rs=np.random.RandomState(0); T=[]
for n in qt1.docs:
    for k,v in qt1.RAW[n].items():
        if not any(qt1.isdoor(n,i,qt1.D[n]['parts'][i]) or (k[0]=='U' and qt1.plate(qt1.D[n]['parts'][i])) for i,q in v) and v[0][1]: T.append((n,k))
T=[T[i] for i in rs.choice(len(T),5000,replace=False)]
for name,f in (('+1',lambda q:q+1),('x2',lambda q:2*q)):
    r=collections.Counter(); ty=collections.defaultdict(list)
    for n,k in T:
        o=by.get((n,k)); hit=False
        if o and qt2.verdict(o)=='정상':
            L=qt1.RAW[n][k]; j=0; old=L[j]; L[j]=(old[0],f(old[1])); hit=qt2.verdict(dict(o,q=o['q']-old[1]+f(old[1]))) in('강','약'); L[j]=old
        r[hit]+=1; ty[qt1.D[n]['meta']['typ']].append(hit)
    print(name,'caught %.1f%%'%(100*r[True]/len(T)),{t:round(100*np.mean(v)) for t,v in ty.items()})
