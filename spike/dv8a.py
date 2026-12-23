import pickle,collections,numpy as np
import dv1,dv2,dv7
D=dv1.D; conf=pickle.load(open('res/dv6t.pkl','rb'))
def isname(sig): return all(k[0]=='C' and 3.0<=k[1]<=3.6 for k,c in sig)
rows=[]
by=collections.defaultdict(list)
for x in conf:
    if x['true']: by[x['doc']].append(x)
for n,X in by.items():
    T,L,C,A=dv2.load(n)
    for x in X:
        a,b,c,r,box=dv7.door_geom(x,L,C,A); G=dv7.tf(x,x['xy']); w=box[2]-box[0]; h=box[3]-box[1]
        others=[o for o in x['ob'] if not isname(o['sig'])]
        for oi,o in enumerate(x['ob']):
            if not isname(o['sig']): continue
            Q=G[o['idx']]; cx,cy=Q.mean(0); u=(cx-box[0])/w; v=(cy-box[1])/h
            # nearest other cutout object distance
            dmin=min([np.abs(G[p['idx']][:,None]-Q[None]).max(-1).min() for p in others] or [1e9])
            rows.append(dict(doc=n,pi=x['pi'],oi=oi,sig=o['sig'],v_=o['v'],u=u,v=v,dmin=dmin,w=w,h=h))
pickle.dump(rows,open('res/name_pos.pkl','wb'))
print(len(rows))
vs=np.array([r['v'] for r in rows]); print('v quantiles',np.round(np.quantile(vs,[.05,.1,.25,.5,.75,.9,.95]),2))
print('hist v',np.histogram(vs,bins=10,range=(0,1))[0])
for r in rows:
    if D[r['doc']]['meta']['name'].startswith(('1202-경기 PKO-2면','1027-백광-PKO-2면(지구','1123-길상-PKO-3면(도암','0714-길상 옥외9면')): print(D[r['doc']]['meta']['name'][:20],r['pi'],r['sig'],r['v_'],round(r['u'],2),round(r['v'],2),round(r['dmin']))
