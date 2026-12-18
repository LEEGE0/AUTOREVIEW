import pickle,collections,numpy as np
R=pickle.load(open('res/clover.pkl','rb'))
def gen(x0,y0,x1,y1,dx,dy,st,first_off=0):
    P=[]; k=0; y=y0
    while y<=y1+0.3:
        off=(first_off if k%2==0 else (first_off+st)%dx) if st else 0
        x=x0+off
        # allow start at x0 or x0+st for alternate rows
        while x<=x1+0.3: P.append((x,y)); x+=dx
        k+=1; y+=dy
    return np.array(P)
def same(A,B,w,h):
    if len(A)!=len(B) or not len(A): return False
    for fx in (0,1):
        for fy in (0,1):
            Q=A.copy()
            if fx: Q[:,0]=w-Q[:,0]
            if fy: Q[:,1]=h-Q[:,1]
            d=np.abs(Q[:,None]-B[None]).max(-1).min(1)
            if (d<=1).all(): return True
    return False
def best_gen(r,ml,mr,mb,mt):
    for fo in (0,r['st']):
        G=gen(ml,mb,r['w']-mr,r['h']-mt,r['dx'],r['dy'],r['st'],fo)
        if same(G,r['P'],r['w'],r['h']): return True
    return False
selfok=sum(best_gen(r,r['ml'],r['mr'],r['mb'],r['mt']) for r in R); print('single full lattice block (regenerable from its own region):',selfok,'of',len(R))
by=collections.defaultdict(list)
for r in R: by[r['pn'] or ('none',r['t'],round(r['h']) if False else 0)].append(r)
tot=cp=rule=rule2=0
for k,v in by.items():
    for r in v:
        tr=[t for t in v if t['doc']!=r['doc']]
        if not tr: continue
        tot+=1
        ss=[t for t in tr if abs(t['w']-r['w'])<=.5 and abs(t['h']-r['h'])<=.5]
        if ss:
            c=collections.Counter((t['n'],t['ml'],t['mb']) for t in ss).most_common(1)[0][0]; t=next(t for t in ss if (t['n'],t['ml'],t['mb'])==c); cp+=same(t['P'],r['P'],r['w'],r['h'])
        # rule: margins = most common margins among others (near-edge anchored); lattice fills between
        m=collections.Counter((t['ml'],t['mr'],t['mb'],t['mt'],t['dx'],t['dy'],t['st']) for t in tr).most_common(3)
        ok=False
        for (ml,mr,mb,mt,dx,dy,st),_ in m[:1]:
            q=dict(r); q.update(dx=dx,dy=dy,st=st)
            for a,b_,c_,d in ((ml,mr,mb,mt),(mr,ml,mb,mt),(ml,mr,mt,mb),(mr,ml,mt,mb)):
                if best_gen(q,a,b_,c_,d): ok=True
        rule+=ok
print('LOO parts',tot,'copy same size',round(100*cp/tot,1),'rule (usual margins + fixed pitch, fill to size)',round(100*rule/tot,1))
