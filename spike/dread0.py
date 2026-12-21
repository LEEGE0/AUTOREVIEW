import pickle,collections,numpy as np,io,contextlib
with contextlib.redirect_stdout(io.StringIO()):
    import doorpick as dp, doorpick2 as d2
from door import D
PR={(r[0],r[1]):r[7] for r in pickle.load(open('res/dcls_all.pkl','rb'))}
ORA=d2.ORA; allp=[(n,q) for n,A,ps in dp.X for q in ps]; doors=[(n,q) for n,q in allp if PR[(n,q['pi'])]>=0.5]
print('doors',len(doors),'drawn true in a view',sum((n,q['pi']) in ORA for n,q in doors),'| general drawn true',sum((n,q['pi']) in ORA and PR[(n,q['pi'])]<0.5 for n,q in allp))
bysize=collections.defaultdict(list)
for n,q in doors: bysize[(q['t'],round(float(q['w'])),round(float(q['h'])))].append((n,q))
def split(q):
    H=q['H']; e=np.minimum.reduce([H[:,0],q['w']-H[:,0],H[:,1],q['h']-H[:,1]]); return H[e<=60],H[e>60]
def eq(A,B):
    if len(A)!=len(B): return False
    if len(A)==0: return True
    d=np.abs(A[:,None,:2]-B[None,:,:2]).max(-1); return bool((d.min(1)<=1.5).all() and (d.min(0)<=1.5).all())
c=collections.Counter(); co=collections.Counter(); ty=collections.defaultdict(collections.Counter)
for n,q in doors:
    cand=[]
    for dx in (-1,0,1):
        for dy in (-1,0,1): cand+= [x for x in bysize.get((q['t'],round(float(q['w']))+dx,round(float(q['h']))+dy),[]) if x[0]!=n]
    cand=[x for x in cand if abs(x[1]['w']-q['w'])<=1 and abs(x[1]['h']-q['h'])<=1]
    if not cand: k='4 크기가 처음'
    elif any(d2.same(q,x[1]) for x in cand): k='1 같은 형상 있음'
    else:
        e,i=split(q); k='2 크기와 가장자리 타공 같고 안쪽만 다름' if any(eq(e,split(x[1])[0]) for x in cand) else '3 크기는 같고 가장자리 타공도 다름'
    c[k]+=1; ty[D[n]['meta']['typ']][k]+=1
    if (n,q['pi']) in ORA: co[k]+=1
for k in sorted(c): print(k,c[k],round(100*c[k]/len(doors),1),'| drawn true in view:',co[k])
for t,v in ty.items(): print(t,sum(v.values()),{k[0]:round(100*x/sum(v.values())) for k,x in sorted(v.items())})
