import pickle,collections,numpy as np,io,contextlib
with contextlib.redirect_stdout(io.StringIO()):
    import doorpick as dp, doorpick2 as d2
picks=pickle.load(open('res/doorpick3.pkl','rb')); XD={n:ps for n,A,ps in dp.X}
c=collections.Counter()
for p in picks:
    if p['ok']: continue
    q=dp.LIB[dp.KEYS[p['ki']]]['q']; H=q['H'].astype(float); best=(0,None)
    for r in XD[p['doc']]:
        B=r['H'].astype(float); T=np.round(B[None,:,:2]-H[:,None,:2]).reshape(-1,2); u,cn=np.unique(T,axis=0,return_counts=True); i=cn.argmax()
        d=np.abs((H[:,:2]+u[i])[:,None]-B[None,:,:2]).max(-1); m=int((d.min(1)<=1.5).sum())
        if m>best[0]: best=(m,r,tuple(u[i]))
    m,r,t=best
    if r is None or m<0.9*len(H): c['no similar real part']+=1; continue
    same_size=abs(r['w']-q['w'])<=1 and abs(r['h']-q['h'])<=1; same_t=r['t']==q['t']; extra=len(r['H'])-m
    c[('holes all found in a real part','size same' if same_size else 'size differs','thick same' if same_t else 'thick differs','real has extra holes' if extra>0 else 'same hole count')]+=1
for k,v in c.most_common(): print(v,k)
