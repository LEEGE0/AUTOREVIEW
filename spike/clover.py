import pickle,collections,numpy as np
def grid(C,w,h):
    """C: array of clover centres. returns dict(pitch px,py, stagger, region, margins, n) or None"""
    P=np.array(sorted(set((round(x,1),round(y,1)) for x,y in C)))
    if len(P)<6: return None
    ys=np.unique(np.round(P[:,1],1)); xs=np.unique(np.round(P[:,0],1))
    # row pitch: most common gap between consecutive distinct y; in-row pitch: most common gap within rows
    dy=collections.Counter(np.round(np.diff(ys),1).tolist()).most_common(1)[0][0] if len(ys)>1 else 0
    gx=collections.Counter()
    for y in ys:
        r=np.sort(P[np.abs(P[:,1]-y)<0.06][:,0]); gx.update(np.round(np.diff(r),1).tolist())
    dx=gx.most_common(1)[0][0] if gx else 0
    r0=np.sort(P[np.abs(P[:,1]-ys[0])<0.06][:,0]); r1=np.sort(P[np.abs(P[:,1]-ys[1])<0.06][:,0]) if len(ys)>1 else r0
    st=round(float((r1[0]-r0[0])%dx),1) if dx else 0
    x0,y0,x1,y1=P[:,0].min(),P[:,1].min(),P[:,0].max(),P[:,1].max()
    return dict(dx=dx,dy=dy,st=st,n=len(P),rows=len(ys),ml=round(x0,1),mr=round(w-x1,1),mb=round(y0,1),mt=round(h-y1,1),w=w,h=h,P=P)
if __name__=='__main__':
    D=pickle.load(open('res/docs3.pkl','rb')); out=[]
    for fn,named in (('res/geo.pkl',True),('res/geo0.pkl',False)):
        G=pickle.load(open(fn,'rb'))
        for n in G:
            for p,g in zip(D[n]['parts'],G[n]):
                if not g: continue
                C=[(x,y) for x,y,d in g['C'] if round(d,1)==0.5]
                if len(C)<6: continue
                r=grid(C,g['w'],g['h'])
                if r: r.update(doc=n,pn=p.get('pn'),t=p['t'],typ=D[n]['meta']['typ']); out.append(r)
    pickle.dump(out,open('res/clover.pkl','wb'))
    print('parts with clover grids',len(out),'named',sum(1 for r in out if r['pn']),'docs',len(set(r['doc'] for r in out)))
    print('pitch (dx,dy,stagger):',collections.Counter((r['dx'],r['dy'],r['st']) for r in out).most_common(8))
    print('n clovers median',np.median([r['n'] for r in out]),'rows',collections.Counter(r['rows'] for r in out).most_common(6))
    print('margins l/r equal',round(100*np.mean([abs(r['ml']-r['mr'])<=1 for r in out]),1),'b/t equal',round(100*np.mean([abs(r['mb']-r['mt'])<=1 for r in out]),1))
    print('pn top',collections.Counter(r['pn'] for r in out).most_common(8)); print('typ',collections.Counter(r['typ'] for r in out))
    print('sizes',collections.Counter((round(r['w']),round(r['h'])) for r in out).most_common(8))
