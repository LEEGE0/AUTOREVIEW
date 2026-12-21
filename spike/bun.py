import pickle,collections,numpy as np,io,contextlib
with contextlib.redirect_stdout(io.StringIO()):
    import doorpick as dp
from door import D
PR={(r[0],r[1]):r[7] for r in pickle.load(open('res/dcls_all.pkl','rb'))}
def bundles(q,gap=60):
    H=q['H'].astype(float); n=len(H); par=list(range(n))
    def f(a):
        while par[a]!=a: par[a]=par[par[a]]; a=par[a]
        return a
    d=np.abs(H[:,None,:2]-H[None,:,:2]).max(-1)
    for i,j in zip(*np.where(np.triu(d<=gap,1))): par[f(i)]=f(j)
    g=collections.defaultdict(list)
    for i in range(n): g[f(i)].append(i)
    out=[]
    for idx in g.values():
        P=H[idx]; x0,y0=P[:,0].min(),P[:,1].min()
        sig=tuple(sorted((int(round(a-x0)),int(round(b-y0)),round(float(c),1)) for a,b,c in P))
        out.append((sig,int(round(x0)),int(round(y0))))
    return out
def build():
    doors=[]
    for n,A,parts in dp.X:
        for q in parts:
            if PR[(n,q['pi'])]>=0.5: doors.append(dict(doc=n,pi=q['pi'],t=q['t'],w=int(round(float(q['w']))),h=int(round(float(q['h']))),nh=len(q['H']),B=bundles(q),pn=q['pn']))
    return doors
def slotkey(b): return (b[0],b[1],b[2])
def has(S,b):
    # tolerant: same sig, pos within 1
    return any((b[0],b[1]+dx,b[2]+dy) in S for dx in (-1,0,1) for dy in (-1,0,1))
if __name__=='__main__':
    doors=build(); pickle.dump(doors,open('res/bun.pkl','wb'))
    sigs=collections.Counter(b[0] for d in doors for b in d['B']); print('doors',len(doors),'bundles',sum(len(d['B']) for d in doors),'distinct bundle shapes',len(sigs),'in>=5 doors',sum(v>=5 for v in sigs.values()))
    print('bundles per door median',np.median([len(d['B']) for d in doors]),'top shapes (n holes, count):',[(len(s),c) for s,c in sigs.most_common(10)])
    fam=collections.defaultdict(list)
    for d in doors: fam[(d['t'],d['w'],d['h'])].append(d)
    st=collections.Counter(); ty=collections.defaultdict(collections.Counter)
    for d in doors:
        F=[e for dw in (-1,0,1) for dh in (-1,0,1) for e in fam.get((d['t'],d['w']+dw,d['h']+dh),[]) if e['doc']!=d['doc']]
        S=set(slotkey(b) for e in F for b in e['B']); G=set(b[0] for e in doors if e['doc']!=d['doc'] for b in e['B']) if False else None
        variants=collections.Counter(frozenset(e['B']) for e in F)
        exact=any(all(has(set(v),b) for b in d['B']) and len(v)==len(d['B']) for v in variants)
        ceil=bool(F) and all(has(S,b) for b in d['B'])
        mode=False
        if variants:
            v=variants.most_common(1)[0][0]; mode=len(v)==len(d['B']) and all(has(set(v),b) for b in d['B'])
        k='no family' if not F else 'exact variant exists' if exact else 'composable from known slots' if ceil else 'needs new slot'
        st[k]+=1; st['mode_ok']+=mode; t=D[d['doc']]['meta']['typ']; ty[t][k]+=1; ty[t]['mode_ok']+=mode
    print(dict(st)); 
    for t,v in ty.items(): print(t,dict(v))
